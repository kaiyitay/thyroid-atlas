"""Compartment abundance as one pre-specified family, and deconvolution validation.

  1. DECLARED FAMILY. Every compartment the atlas resolves is tested against nodal status on the
     same patients, base and subtype-adjusted, with FDR across the whole family rather than for
     fibroblasts alone. The family is fixed in advance as all eleven compartments; nothing is
     selected into it.

  2. VALIDATION OF THE ESTIMATED FRACTIONS. Four checks, of which only the first is external:
       (a) against ABSOLUTE purity - the estimated thyrocyte fraction (malignant + non-malignant)
           against the consensus purity call, which comes from copy number and is independent of the
           expression used here. The only genuinely external check available.
       (b) convergent validity - each estimated fraction against a canonical marker score computed
           directly from the TCGA expression matrix, not from the atlas reference.
       (c) identifiability on simulated mixtures - synthetic bulk profiles built from the reference
           at known proportions and re-deconvolved. Because the mixtures are generated from the same
           compartment means used to solve them, this bounds conditioning and noise sensitivity; it
           is NOT independent validation and is labelled as such.
       (d) sensitivity to the marker-panel size (25 / 50 / 100 genes per compartment).

Method. The reference is the mean log1p expression of each of the eleven atlas compartments
(results/v3_fna/inputs/sc_compartment_means.tsv.gz). Marker genes are the 50 genes per compartment
with the largest log2 ratio of that compartment's mean to the highest of the others, pooled and
deduplicated. Both reference and bulk are returned to linear scale, each TCGA profile is regressed
on the reference by non-negative least squares (scipy.optimize.nnls, no intercept), and the
coefficients are scaled to sum to one. There is no cross-platform normalisation and no confidence
interval on a fraction: these are point estimates from a constrained linear fit.

Output: results/v5_abundance/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, fit_logit, fdr, purity, score_signature

OUT = f'{ROOT}/results/v5_abundance'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)
T = TCGA()
idx = T.Et.index
sd = lambda s: s / s.std()

pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUBTYPE = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(idx)

CM = pd.read_csv(f'{ROOT}/results/v3_fna/inputs/sc_compartment_means.tsv.gz', sep='\t', index_col=0)
CM = CM.loc[CM.index.intersection(T.Et.columns)].astype(float)
COMPARTMENTS = list(CM.columns)
print(f'reference: {CM.shape[0]} genes x {len(COMPARTMENTS)} compartments')


def markers(n_per):
    mk = set()
    for c in CM.columns:
        other = CM.drop(columns=c).max(1)
        mk |= set((np.log2(CM[c] + 0.1) - np.log2(other + 0.1)).nlargest(n_per).index)
    return sorted(mk)


def deconvolve(E, n_per=50):
    mk = markers(n_per)
    mk = [g for g in mk if g in E.columns]
    ref = np.expm1(CM.loc[mk].values)
    lin = 2 ** E[mk] - 1
    FR = pd.DataFrame([nnls(ref, lin.loc[i].values)[0] for i in lin.index],
                      index=lin.index, columns=COMPARTMENTS)
    return FR.div(FR.sum(1), axis=0).fillna(0), len(mk)


FR, n_mk = deconvolve(T.Et, 50)
FR.to_csv(f'{OUT}/table_compartment_fractions.tsv', sep='\t')
print(f'deconvolution on {n_mk} marker genes; median fractions:')
print(FR.median().round(4).to_string())

# ---------------------------------------------------------------- (a) against ABSOLUTE purity
PUR = purity().reindex(idx)
thyro = FR['Malignant thyrocyte'] + FR['Non-malignant thyrocyte']
d = pd.concat([PUR.rename('absolute_purity'), thyro.rename('thyrocyte_fraction'),
               FR['Malignant thyrocyte'].rename('malignant_fraction')], axis=1).dropna()
val_a = dict(n=len(d),
             pearson_thyrocyte_vs_purity=float(stats.pearsonr(d.absolute_purity, d.thyrocyte_fraction)[0]),
             p_thyrocyte=float(stats.pearsonr(d.absolute_purity, d.thyrocyte_fraction)[1]),
             spearman_thyrocyte_vs_purity=float(stats.spearmanr(d.absolute_purity, d.thyrocyte_fraction)[0]),
             pearson_malignant_vs_purity=float(stats.pearsonr(d.absolute_purity, d.malignant_fraction)[0]),
             mean_abs_difference=float((d.absolute_purity - d.thyrocyte_fraction).abs().mean()),
             mean_signed_difference=float((d.thyrocyte_fraction - d.absolute_purity).mean()))
print('\n=== (a) external check against ABSOLUTE purity ===')
print(pd.Series(val_a).round(4).to_string())

# ---------------------------------------------------------------- (b) convergent validity
PANELS = {
    'T/NK': ['CD3D', 'CD3E', 'CD2', 'IL7R', 'NKG7', 'GNLY', 'KLRD1'],
    'B': ['MS4A1', 'CD79A', 'CD79B', 'BANK1', 'TNFRSF13C'],
    'Plasma': ['MZB1', 'JCHAIN', 'DERL3', 'TNFRSF17', 'XBP1'],
    'Myeloid': ['LYZ', 'CD68', 'CSF1R', 'AIF1', 'ITGAM'],
    'pDC': ['LILRA4', 'IRF7', 'CLEC4C', 'GZMB', 'IL3RA'],
    'Mast': ['TPSAB1', 'TPSB2', 'CPA3', 'MS4A2', 'KIT'],
    'Endothelial': ['PECAM1', 'VWF', 'CDH5', 'CLDN5', 'EGFL7'],
    'Fibroblast': ['COL1A1', 'COL1A2', 'DCN', 'LUM', 'PDGFRA', 'FAP'],
    'Pericyte/SMC': ['RGS5', 'ACTA2', 'MYH11', 'NOTCH3', 'PDGFRB'],
    'Malignant thyrocyte': ['TG', 'TPO', 'EPCAM', 'KRT19', 'KRT18'],
    'Non-malignant thyrocyte': ['TG', 'TPO', 'TSHR', 'SLC5A5', 'DIO1'],
}
conv = []
for c, genes in PANELS.items():
    sc, ng = score_signature(T.Et, genes)
    dd = pd.concat([FR[c].rename('frac'), sc.rename('marker')], axis=1).dropna()
    r = stats.spearmanr(dd.frac, dd.marker)
    conv.append(dict(compartment=c, n_marker_genes=ng, n=len(dd),
                     spearman_fraction_vs_marker_score=float(r[0]), p=float(r[1])))
CONV = pd.DataFrame(conv)
CONV['FDR'] = fdr(CONV.p)
CONV.to_csv(f'{OUT}/table_convergent_validity.tsv', sep='\t', index=False)
print('\n=== (b) convergent validity against canonical marker panels ===')
print(CONV.round(4).to_string(index=False))

# ---------------------------------------------------------------- (c) simulated mixtures
mk = [g for g in markers(50) if g in T.Et.columns]
ref_lin = np.expm1(CM.loc[mk].values)
sim_rows = []
for noise in (0.0, 0.1, 0.25):
    true_all, est_all = [], []
    for _ in range(300):
        w = rng.dirichlet(np.ones(len(COMPARTMENTS)) * 0.7)
        b = ref_lin @ w
        if noise:
            b = b * rng.lognormal(0, noise, size=b.shape)
        est = nnls(ref_lin, b)[0]
        est = est / est.sum() if est.sum() else est
        true_all.append(w)
        est_all.append(est)
    Tm, Em = np.array(true_all), np.array(est_all)
    sim_rows.append(dict(
        multiplicative_noise_sd=noise, n_mixtures=len(Tm),
        pearson_overall=float(stats.pearsonr(Tm.ravel(), Em.ravel())[0]),
        mean_abs_error=float(np.abs(Tm - Em).mean()),
        worst_compartment=COMPARTMENTS[int(np.argmax(np.abs(Tm - Em).mean(0)))],
        worst_compartment_mae=float(np.abs(Tm - Em).mean(0).max()),
        fibroblast_pearson=float(stats.pearsonr(Tm[:, COMPARTMENTS.index('Fibroblast')],
                                                Em[:, COMPARTMENTS.index('Fibroblast')])[0]),
        fibroblast_mae=float(np.abs(Tm - Em).mean(0)[COMPARTMENTS.index('Fibroblast')])))
SIM = pd.DataFrame(sim_rows)
SIM.to_csv(f'{OUT}/table_simulation_recovery.tsv', sep='\t', index=False)
print('\n=== (c) recovery on simulated mixtures (NOT independent: built from the same reference) ===')
print(SIM.round(4).to_string(index=False))

# ---------------------------------------------------------------- (d) marker-panel sensitivity
pan_rows = []
FRS = {50: FR}
for n_per in (25, 100):
    FRS[n_per] = deconvolve(T.Et, n_per)[0]
for n_per, Fx in FRS.items():
    for c in COMPARTMENTS:
        dd = pd.concat([FR[c].rename('a'), Fx[c].rename('b')], axis=1).dropna()
        pan_rows.append(dict(n_markers_per_compartment=n_per, compartment=c,
                             spearman_with_50gene_panel=float(stats.spearmanr(dd.a, dd.b)[0]),
                             median_fraction=float(Fx[c].median())))
PAN = pd.DataFrame(pan_rows)
PAN.to_csv(f'{OUT}/table_panel_sensitivity.tsv', sep='\t', index=False)
print('\n=== (d) sensitivity to marker-panel size (agreement with the 50-gene panel) ===')
print(PAN.pivot_table(index='compartment', columns='n_markers_per_compartment',
                      values='spearman_with_50gene_panel').round(3).to_string())

# ---------------------------------------------------------------- the declared family
fam = []
for ep in ['N1', 'N1_strict']:
    y = T.nodal[ep]
    pop = T.population(ep, SUBTYPE.rename('subtype'))
    yy = y.reindex(pop)
    cov = T.COV.reindex(pop)
    sc = sd(SUBTYPE.reindex(pop)).rename('subtype')
    for c in COMPARTMENTS:
        x = sd(FR[c].reindex(pop)).rename('x')
        r = dict(endpoint=ep, compartment=c, n=len(pop), n_pos=int(yy.sum()),
                 median_fraction=float(FR[c].reindex(pop).median()))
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
        fam.append(r)
FAM = pd.DataFrame(fam)
for ep, g in FAM.groupby('endpoint'):
    FAM.loc[g.index, 'FDR_base'] = fdr(g.p_base)
    FAM.loc[g.index, 'FDR_adj'] = fdr(g.p_adj)
FAM.to_csv(f'{OUT}/table_abundance_family.tsv', sep='\t', index=False)
print('\n=== the declared family: all 11 compartments against nodal status ===')
print(FAM[['endpoint', 'compartment', 'n', 'OR_base', 'p_base', 'FDR_base',
           'OR_adj', 'lo_adj', 'hi_adj', 'p_adj', 'FDR_adj']].round(4).to_string(index=False))

json.dump(dict(seed=SEED, n_marker_genes=n_mk, compartments=COMPARTMENTS,
               validation_absolute_purity=val_a,
               convergent_validity=CONV.round(4).to_dict('records'),
               simulation=SIM.round(4).to_dict('records'),
               family=FAM.round(5).to_dict('records')),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print(f'\nwritten to {OUT}')
