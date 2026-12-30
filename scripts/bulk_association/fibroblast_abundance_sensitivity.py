"""Sensitivity of the fibroblast abundance result.

On the TCGA matrix the non-negative least-squares solution is extremely sparse: the fibroblast
fraction is exactly zero in 63% of patients and above 1% in 17%, and three compartments (Mast, pDC,
Plasma) are zero in more than 96%, which is why their models degenerate. The reference is well
conditioned on synthetic mixtures (compartment_abundance), so the sparsity is a reference-to-bulk
mismatch rather than a numerical failure: the real profiles do not lie in the span of eleven atlas
compartment means, and the constrained fit sets most coefficients to the boundary.

A variable identically zero for most of the cohort is not a graded abundance, so "OR per standard
deviation of deconvolved fibroblast abundance" does not describe what was fitted. The association is
re-tested under four parameterisations of the same biology, on identical patients:

  1. the NNLS fraction per SD, as originally reported;
  2. a binary indicator of any detectable fibroblast signal, which is what the fraction mostly
     encodes;
  3. the fraction among patients in whom it is non-zero, which asks whether the graded part carries
     anything;
  4. a continuous marker score (COL1A1, COL1A2, DCN, LUM, PDGFRA, FAP) scored directly on the TCGA
     matrix, which needs no deconvolution and agrees with the fraction at rho = 0.71.

Parameterisation 4 is preferred: continuous, defined for every patient, independent of the atlas
reference, and validated against the fraction.

Output: results/v5_abundance/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, fit_logit, fdr, score_signature

OUT = f'{ROOT}/results/v5_abundance'
T = TCGA()
idx = T.Et.index
sd = lambda s: s / s.std()

pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUBTYPE = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(idx)

FR = pd.read_csv(f'{OUT}/table_compartment_fractions.tsv', sep='\t', index_col=0)
FIB = FR['Fibroblast']
MARK = ['COL1A1', 'COL1A2', 'DCN', 'LUM', 'PDGFRA', 'FAP']
FIBM, ng = score_signature(T.Et, MARK)
dd = pd.concat([FIB.rename('frac'), FIBM.rename('mark')], axis=1).dropna()
print(f'fibroblast marker score on {ng}/{len(MARK)} genes; '
      f'Spearman with NNLS fraction rho = {stats.spearmanr(dd.frac, dd.mark)[0]:.3f}')
print(f'NNLS fraction: zero in {100 * (FIB < 1e-9).mean():.1f}% of 505 patients, '
      f'above 1% in {100 * (FIB > 0.01).mean():.1f}%')

VARIANTS = {
    '1. NNLS fraction per SD': lambda pop: sd(FIB.reindex(pop)),
    '2. any detectable fibroblast (binary)': lambda pop: (FIB.reindex(pop) > 1e-9).astype(float),
    '3. NNLS fraction per SD, non-zero patients only': None,       # handled separately
    '4. marker score per SD (no deconvolution)': lambda pop: sd(FIBM.reindex(pop)),
}

rows = []
for ep in ['N1', 'N1_strict']:
    y = T.nodal[ep]
    pop = T.population(ep, SUBTYPE.rename('subtype'))
    for name, fn in VARIANTS.items():
        if name.startswith('3.'):
            sub_pop = pop[FIB.reindex(pop) > 1e-9]
            x = sd(FIB.reindex(sub_pop)).rename('x')
            use = sub_pop
        else:
            use = pop
            x = fn(pop).rename('x')
        yy = y.reindex(use)
        cov = T.COV.reindex(use)
        sc = sd(SUBTYPE.reindex(use)).rename('subtype')
        r = dict(endpoint=ep, parameterisation=name, n=len(use), n_pos=int(yy.sum()))
        f0, _ = fit_logit(yy, pd.concat([cov, x], axis=1))
        if f0 is not None:
            ci = f0.conf_int().loc['x']
            r.update(OR_base=float(np.exp(f0.params['x'])), lo_base=float(np.exp(ci[0])),
                     hi_base=float(np.exp(ci[1])), p_base=float(f0.pvalues['x']))
        f1, _ = fit_logit(yy, pd.concat([cov, sc, x], axis=1))
        if f1 is not None:
            ci = f1.conf_int().loc['x']
            r.update(OR_adj=float(np.exp(f1.params['x'])), lo_adj=float(np.exp(ci[0])),
                     hi_adj=float(np.exp(ci[1])), p_adj=float(f1.pvalues['x']))
        rows.append(r)
S = pd.DataFrame(rows)
S.to_csv(f'{OUT}/table_fibroblast_parameterisations.tsv', sep='\t', index=False)
print('\n=== the fibroblast association under four parameterisations ===')
print(S[['endpoint', 'parameterisation', 'n', 'n_pos', 'OR_base', 'p_base',
         'OR_adj', 'lo_adj', 'hi_adj', 'p_adj']].round(4).to_string(index=False))

# the marker-score family, for comparison with the NNLS family in compartment_abundance
PANELS = {
    'T/NK': ['CD3D', 'CD3E', 'CD2', 'IL7R', 'NKG7', 'GNLY', 'KLRD1'],
    'B': ['MS4A1', 'CD79A', 'CD79B', 'BANK1', 'TNFRSF13C'],
    'Plasma': ['MZB1', 'JCHAIN', 'DERL3', 'TNFRSF17', 'XBP1'],
    'Myeloid': ['LYZ', 'CD68', 'CSF1R', 'AIF1', 'ITGAM'],
    'pDC': ['LILRA4', 'IRF7', 'CLEC4C', 'GZMB', 'IL3RA'],
    'Mast': ['TPSAB1', 'TPSB2', 'CPA3', 'MS4A2', 'KIT'],
    'Endothelial': ['PECAM1', 'VWF', 'CDH5', 'CLDN5', 'EGFL7'],
    'Fibroblast': MARK,
    'Pericyte/SMC': ['RGS5', 'ACTA2', 'MYH11', 'NOTCH3', 'PDGFRB'],
    'Thyrocyte (TG/TPO/TSHR)': ['TG', 'TPO', 'TSHR', 'SLC5A5', 'DIO1'],
}
mrows = []
for ep in ['N1', 'N1_strict']:
    y = T.nodal[ep]
    pop = T.population(ep, SUBTYPE.rename('subtype'))
    yy = y.reindex(pop)
    cov = T.COV.reindex(pop)
    sc = sd(SUBTYPE.reindex(pop)).rename('subtype')
    for c, genes in PANELS.items():
        s_, n_ = score_signature(T.Et, genes)
        x = sd(s_.reindex(pop)).rename('x')
        r = dict(endpoint=ep, compartment=c, n_genes=n_, n=len(pop), n_pos=int(yy.sum()))
        f0, _ = fit_logit(yy, pd.concat([cov, x], axis=1))
        if f0 is not None:
            r.update(OR_base=float(np.exp(f0.params['x'])), p_base=float(f0.pvalues['x']))
        f1, _ = fit_logit(yy, pd.concat([cov, sc, x], axis=1))
        if f1 is not None:
            ci = f1.conf_int().loc['x']
            r.update(OR_adj=float(np.exp(f1.params['x'])), lo_adj=float(np.exp(ci[0])),
                     hi_adj=float(np.exp(ci[1])), p_adj=float(f1.pvalues['x']))
        mrows.append(r)
M = pd.DataFrame(mrows)
for ep, g in M.groupby('endpoint'):
    M.loc[g.index, 'FDR_base'] = fdr(g.p_base)
    M.loc[g.index, 'FDR_adj'] = fdr(g.p_adj)
M.to_csv(f'{OUT}/table_marker_score_family.tsv', sep='\t', index=False)
print('\n=== the same family built from marker scores instead of deconvolution ===')
print(M[['endpoint', 'compartment', 'OR_base', 'p_base', 'FDR_base',
         'OR_adj', 'lo_adj', 'hi_adj', 'p_adj', 'FDR_adj']].round(4).to_string(index=False))

json.dump(dict(seed=SEED,
               pct_zero_fibroblast=float(100 * (FIB < 1e-9).mean()),
               spearman_fraction_vs_marker=float(stats.spearmanr(dd.frac, dd.mark)[0]),
               parameterisations=S.round(5).to_dict('records'),
               marker_family=M.round(5).to_dict('records')),
          open(f'{OUT}/summary_fibroblast.json', 'w'), indent=1)
print(f'\nwritten to {OUT}')
