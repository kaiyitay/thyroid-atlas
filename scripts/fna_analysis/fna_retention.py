"""FNA signature retention: atlas-wide analysis of which signatures survive aspiration.

Units
  * 38 single-cell state signatures (09c)
  * 14 cell-restricted pathway signatures (pathway genes restricted to the compartment that carries them, 10)
  * 60 unrestricted pathways / gene sets (Hallmarks + thyroid-specific), assigned to the compartment with the
    highest single-cell mean expression (secondary tier: bulk pathway activity, not cell-specific)

Specimens
  TCGA      resected primary tumour, RNA-seq (n~500)                        reference tissue
  GSE60542  resected primary tumour, Affymetrix array (n=28 primaries)       platform-matched tissue control
  FNA       E-MTAB-16876, Affymetrix HTA 2.0 (n=20: 6 benign, 6 cancer nodule missed, 8 cancer nodule sampled)
No public dataset has FNA and tissue from the same nodules, so retention is benchmarked against tissue cohorts.

Two separate questions
  DETECTION     are the genes measurable above background?   per-gene median within-sample percentile (>=25 = detected)
  COORDINATION  do the genes still co-vary as a programme?     mean pairwise Spearman (coherence), against
                (i) expression-matched random gene sets (null, empirical p, BH-FDR) and
                (ii) the distribution of tissue coherence in random subsets of 20 TCGA tumours (sample-size control)
  Gene level    leave-one-out correlation with the rest of the signature vs 95th pct of random genes (as 12)

Determinants tested
  biological  host compartment; state abundance in tumour (scRNA); matrix-embedded vs dissociable cell types
  technical   platform (array tissue control); n=20 (subsampling); expression level near array background;
              blood admixture (haemoglobin index; HPA blood-cell expression); benign / missed-nodule admixture;
              ex vivo immediate-early stress response
"""
import os, sys, json, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.bulk_cohorts import load_bulk_cohorts
RAW = f'{ROOT}/data/raw'
OUT = f'{ROOT}/results/v3_fna/retention'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(13)

# ---------------------------------------------------------------- signatures
# Everything the retention analysis scores comes from export_state_signatures.py, which writes the
# state signatures, their compartment, the per-sample abundances and the compartment means for the
# atlas the figures use.
B = f'{ROOT}/results/v3_fna/inputs'
TR = json.load(open(f'{B}/tracked_signatures.json'))
NAMES = json.load(open(f'{B}/state_names.json'))
state_comp = pd.Series(json.load(open(f'{B}/state_compartment.json')))
SS = json.load(open(f'{B}/state_signatures.json'))
CM = pd.read_csv(f'{B}/sc_compartment_means.tsv.gz', sep='\t', index_col=0)
SIG = {}
for s, g in SS.items():
    SIG[NAMES.get(s, s)] = dict(genes=g, tier='state', compartment=state_comp[s], state_id=s)
for k, v in TR.items():
    if k.startswith(('L-R', 'State')): continue
    comp, path = k.split('-restricted: ')
    SIG[f'{path} [{comp}]'] = dict(genes=v, tier='cell-restricted pathway', compartment=comp)
CM = CM.drop(columns=['Unresolved lymphoid'], errors='ignore')
GS = json.load(open(f'{ROOT}/data/processed/gene_sets_used.json'))
# Eight sets stay in the JSON - Supplementary Table S8a publishes their gene lists and Table S11d
# explains each one - but are not scored, here or anywhere else. Two take genes that Pu et al. name
# in passing rather than any set that paper reports; two are lists no publication defines; and four
# borrow the names of published CAF and macrophage taxonomies whose gene lists they do not use.
# The atlas's own state and population signatures are unaffected: they are derived from the data.
WITHDRAWN = {'Dedifferentiation-like (Pu 2021)', 'Metallothioneins (LN, Pu 2021)',
             'KRT19/FN1 invasive epithelium', 'MHC-II antigen presentation',
             'SPP1+ TAM', 'M2-like / CCL18 TAM', 'myCAF', 'iCAF'}
assert WITHDRAWN <= set(GS), sorted(WITHDRAWN - set(GS))
for k, v in GS.items():
    if k in WITHDRAWN: continue
    gg = [x for x in v if x in CM.index]
    if len(gg) < 5: continue
    SIG[f'{k} (bulk)'] = dict(genes=v, tier='bulk pathway', compartment=CM.loc[gg].mean().idxmax())

CLASS = {'Malignant thyrocyte': 'Malignant epithelium', 'Non-malignant thyrocyte': 'Malignant epithelium',
         'Fibroblast': 'Stroma (fibroblast/mural)', 'Pericyte/SMC': 'Stroma (fibroblast/mural)',
         'Endothelial': 'Endothelium', 'Myeloid': 'Myeloid',
         'CD8 T': 'Lymphoid', 'CD4/naive T': 'Lymphoid', 'Treg': 'Lymphoid', 'NK': 'Lymphoid', 'B': 'Lymphoid', 'Plasma': 'Lymphoid',
         'T/NK': 'Lymphoid', 'Mast': 'Myeloid', 'pDC': 'Myeloid'}
CCOL = {'Malignant epithelium': '#d7301f', 'Stroma (fibroblast/mural)': '#8c510a', 'Endothelium': '#c51b7d',
        'Myeloid': '#e6ab02', 'Lymphoid': '#2166ac'}
for v in SIG.values(): v['class'] = CLASS.get(v['compartment'], 'Other')

# ---------------------------------------------------------------- state abundance in tumour (scRNA)
fr = pd.read_csv(f'{B}/sample_state_fractions.tsv', sep='\t')
cf = pd.read_csv(f'{B}/sample_compartment_fractions.tsv', sep='\t', index_col=0)
tum = cf.index[cf['Malignant thyrocyte'] > 0.05]
fr = fr[fr['sample'].isin(tum)]
fr['abs'] = fr.frac * [cf.loc[s, c] for s, c in zip(fr['sample'], fr.compartment)]
abund_state = fr.groupby('state')['abs'].mean()
abund_comp = cf.loc[tum].mean()

# ---------------------------------------------------------------- expression matrices
_C = load_bulk_cohorts()
tpm, samp, arr60, prim60, ch60 = _C.tpm, _C.samp, _C.arr, _C.prim, _C.ch
T = np.log2(tpm[samp['sample'].values].T + 1)
A60 = arr60[prim60.index].T.astype(float)
fna = pd.read_csv(f'{ROOT}/data/processed/emtab16876_fna_gene_rma.tsv.gz', sep='\t', index_col=0).T
sd = pd.read_csv(f'{RAW}/E-MTAB-16876/E-MTAB-16876.sdrf.txt', sep='\t').set_index('Assay Name').loc[fna.index]
fgrp = pd.Series(np.where(sd['Characteristics[disease]'] == 'thyroid cancer',
                          np.where(sd['Characteristics[nodule_punctured]'] == 'yes', 'sampled', 'missed'), 'benign'), index=fna.index)
U = T.columns.intersection(fna.columns).intersection(A60.columns)
T, A60, Fn = T[U], A60[U], fna[U]
print('universe genes', len(U), 'TCGA', T.shape[0], 'GSE60542', A60.shape[0], 'FNA', Fn.shape[0])
COH = {'TCGA': T, 'GSE60542': A60, 'FNA': Fn, 'FNA cancer only': Fn[fgrp != 'benign']}
pct = lambda E: E.rank(axis=1, pct=True).median() * 100
P = {k: pct(E) for k, E in COH.items()}
gmean = {k: E.mean() for k, E in COH.items()}


def rz(d):
    return (d - d.median()) / (1.4826 * (d - d.median()).abs().median())


dz_seq = rz(P['FNA'] - P['TCGA'])      # FNA vs RNA-seq tissue
dz_arr = rz(P['FNA'] - P['GSE60542'])  # FNA vs array tissue (platform-matched)

# ranked matrices for fast Spearman
stdz = lambda D: D.apply(lambda c: (c - c.mean()) / (c.std(ddof=0) or 1))
RK = {k: stdz(E.rank()) for k, E in COH.items()}
# technical axis: first principal component of the rank matrix. In FNA (46% of variance) and TCGA (29%) its gene
# loadings run against mean expression (signal vs background / RNA-quality axis). Residualising it is a sensitivity
# analysis; GSE60542 PC1 is an immune axis (biological) and is left alone.
TECH, TECH_INFO = {}, {}
for k in ['TCGA', 'FNA']:
    M = RK[k].fillna(0).values; u, s_, vt = np.linalg.svd(M - M.mean(0), full_matrices=False)
    load = pd.Series(vt[0], index=RK[k].columns)
    sgn = np.sign(np.corrcoef(load, gmean[k])[0, 1]) * -1       # orient: high score = more background-like
    TECH[k] = pd.Series(u[:, 0] * s_[0] * sgn, index=RK[k].index)
    TECH_INFO[k] = dict(var_explained=float(s_[0] ** 2 / np.sum(s_ ** 2)), loading_vs_mean_r=float(np.corrcoef(load * sgn, gmean[k])[0, 1]))
    resid = M - np.outer(u[:, 0] * s_[0], vt[0])
    RK[f'{k} adj'] = stdz(pd.DataFrame(resid, index=RK[k].index, columns=RK[k].columns))
    COH[f'{k} adj'] = COH[k]; gmean[f'{k} adj'] = gmean[k]
print('technical axis', TECH_INFO)


def coh(k, genes, rows=None):
    R = RK[k][genes] if rows is None else stdz(RK[k].iloc[rows][genes].rank())
    R = R.loc[:, R.std() > 0]
    if R.shape[1] < 2: return np.nan
    C = (R.T.values @ R.values) / R.shape[0]
    return C[np.triu_indices_from(C, 1)].mean()


BINS = {k: pd.qcut(gmean[k].rank(method='first'), 25, labels=False) for k in COH}
BIN_MEMBERS = {k: {b: np.array(BINS[k].index[BINS[k] == b]) for b in range(25)} for k in COH}


def null_coh(k, genes, n=300):
    bins = BINS[k][genes].values
    out = np.empty(n)
    for i in range(n):
        rs = list({rng.choice(BIN_MEMBERS[k][b]) for b in bins})
        out[i] = coh(k, rs)
    return out


SUB = [rng.choice(T.shape[0], 20, replace=False) for _ in range(200)]
SUB60 = [rng.choice(A60.shape[0], 20, replace=False) for _ in range(200)]

hpa = pd.read_csv(f'{RAW}/HPA/proteinatlas.tsv', sep='\t', usecols=['Gene', 'RNA blood cell distribution'])
hpa = hpa.drop_duplicates('Gene').set_index('Gene')
blood_gene = hpa['RNA blood cell distribution'].fillna('').str.contains('Detected in')
HB = [x for x in ['HBB', 'HBA1', 'HBA2', 'HBD', 'ALAS2', 'CA1'] if x in U]
hb_idx = {k: RK[k][HB].mean(1) for k in COH}

# ---------------------------------------------------------------- per signature
rows, generows = [], []
for name, v in SIG.items():
    gg = [x for x in dict.fromkeys(v['genes']) if x in U]
    if len(gg) < 3: continue
    r = dict(signature=name, tier=v['tier'], compartment=v['compartment'], cls=v['class'], n_genes=len(v['genes']), n_measured=len(gg))
    for k in ['TCGA', 'GSE60542', 'FNA']:
        r[f'detected_frac_{k}'] = np.mean(P[k][gg] >= 25)
        r[f'median_pct_{k}'] = P[k][gg].median()
    r['median_dz_vs_seq'] = dz_seq[gg].median(); r['median_dz_vs_array'] = dz_arr[gg].median()
    r['blood_gene_frac'] = np.mean([bool(blood_gene.get(x, False)) for x in gg])
    for k in ['TCGA', 'TCGA adj', 'GSE60542', 'FNA', 'FNA adj', 'FNA cancer only']:
        c = coh(k, gg); nl = null_coh(k, gg, 300 if not k.startswith('TCGA') else 150)
        r[f'coh_{k}'] = c; r[f'null_{k}'] = np.nanmean(nl); r[f'p_{k}'] = (1 + np.sum(nl >= c)) / (1 + len(nl))
    t20 = np.array([coh('TCGA adj', gg, s) for s in SUB[:100]])
    r['coh_TCGAadj_n20_median'] = np.nanmedian(t20)
    a20 = np.array([coh('GSE60542', gg, s) for s in SUB60[:100]])
    r['coh_tissue_n20_median'], r['coh_tissue_n20_p05'], r['coh_tissue_n20_p95'] = np.nanmedian(a20), np.nanpercentile(a20, 5), np.nanpercentile(a20, 95)
    r['FNA_pct_in_tissue_n20'] = np.mean(a20 <= r['coh_FNA']) * 100
    # excess coherence over expression-matched null; tissue reference = array tissue, n=20 subsets
    r['excess_tissue'] = r['coh_tissue_n20_median'] - r['null_GSE60542']
    r['excess_TCGAadj'] = r['coh_TCGAadj_n20_median'] - r['null_TCGA adj']
    r['excess_FNA'] = r['coh_FNA'] - r['null_FNA']; r['excess_FNAadj'] = r['coh_FNA adj'] - r['null_FNA adj']
    ex_t = r['excess_tissue']
    r['coord_retention'] = r['excess_FNA'] / ex_t if ex_t > 0.05 else np.nan
    r['coord_retention_adj'] = r['excess_FNAadj'] / ex_t if ex_t > 0.05 else np.nan
    s = RK['FNA'][gg].mean(1); r['r_tech_FNA'] = stats.spearmanr(s, TECH['FNA'])[0]
    s = RK['TCGA'][gg].mean(1); r['r_tech_TCGA'] = stats.spearmanr(s, TECH['TCGA'])[0]
    # blood admixture: score correlation with haemoglobin index
    for k in ['TCGA', 'FNA']:
        s = RK[k][gg].mean(1); r[f'r_hb_{k}'] = stats.spearmanr(s, hb_idx[k])[0]
    s = RK['FNA'][gg].mean(1)
    for a_, b_ in [('sampled', 'benign'), ('sampled', 'missed')]:
        u = stats.mannwhitneyu(s[fgrp == a_], s[fgrp == b_])
        r[f'AUROC_{a_}_vs_{b_}'] = u.statistic / ((fgrp == a_).sum() * (fgrp == b_).sum()); r[f'p_{a_}_vs_{b_}'] = u.pvalue
    if v['tier'] == 'state':
        r['abundance_tumour'] = abund_state.get(v['state_id'], np.nan)
    r['abundance_compartment'] = abund_comp.get(v['compartment'], np.nan)
    # gene level (states + restricted pathways)
    if v['tier'] != 'bulk pathway':
        for k in ['GSE60542', 'FNA']:
            Z = RK[k][gg]; sc = Z.mean(1)
            for x in gg:
                rest = Z.drop(columns=x).mean(1)
                generows.append(dict(signature=name, cohort=k, gene=x, loo=np.corrcoef(Z[x], rest)[0, 1]))
        pool = U.difference(gg); pick = rng.choice(pool, 1000, replace=False)
        for k in ['GSE60542', 'FNA']:
            sc = RK[k][gg].mean(1); nl = RK[k][pick].apply(lambda c: np.corrcoef(c, sc)[0, 1])
            r[f'loo_null95_{k}'] = np.nanpercentile(nl, 95)
    rows.append(r)
    print(f"{name[:60]:60s} det FNA {r['detected_frac_FNA']:.2f}  coh T {r['coh_TCGA']:.2f} A {r['coh_GSE60542']:.2f} F {r['coh_FNA']:.2f} (p {r['p_FNA']:.3f})")

R = pd.DataFrame(rows)
for k in ['TCGA', 'TCGA adj', 'GSE60542', 'FNA', 'FNA adj', 'FNA cancer only']:
    R[f'FDR_{k}'] = np.nan
    for t in R.tier.unique():
        m = R.tier == t
        R.loc[m, f'FDR_{k}'] = multipletests(R.loc[m, f'p_{k}'], method='fdr_bh')[1]

# gene-level retention
GL = pd.DataFrame(generows).pivot_table(index=['signature', 'gene'], columns='cohort', values='loo').reset_index()
GL = GL.merge(R[['signature', 'loo_null95_GSE60542', 'loo_null95_FNA', 'cls', 'tier', 'compartment']], on='signature')
GL['coexpr_tissue'] = GL.GSE60542 > GL.loo_null95_GSE60542
GL['detected_FNA'] = GL.gene.map(P['FNA']) >= 25
GL['coexpr_FNA'] = GL.FNA > GL.loo_null95_FNA
GL['retained'] = GL.detected_FNA & GL.coexpr_FNA
for k in ['TCGA', 'GSE60542', 'FNA']: GL[f'pct_{k}'] = GL.gene.map(P[k])
GL['dz_vs_array'] = GL.gene.map(dz_arr); GL['dz_vs_seq'] = GL.gene.map(dz_seq)
GL['blood_gene'] = GL.gene.map(lambda x: bool(blood_gene.get(x, False)))
GL.to_csv(f'{OUT}/table_gene_level_retention.tsv', sep='\t', index=False)
gsum = GL.groupby('signature').agg(n=('gene', 'size'), coexpr_tissue=('coexpr_tissue', 'mean'),
                                    retained_frac=('retained', 'mean'),
                                    retained_of_coexpr=('retained', lambda s: s[GL.loc[s.index, 'coexpr_tissue']].mean()))
R = R.merge(gsum[['coexpr_tissue', 'retained_frac', 'retained_of_coexpr']], left_on='signature', right_index=True, how='left')


# ---------------------------------------------------------------- categories
def det_cat(f):
    return 'well detected' if f >= 0.7 else ('partly detected' if f >= 0.4 else 'poorly detected')


def coord_cat(r):
    tissue_ok = (r.FDR_GSE60542 < 0.05) and (r.excess_tissue > 0.05)
    if not tissue_ok: return 'not coordinated in tissue'
    if r.FDR_FNA < 0.05 and r.coh_FNA >= r.coh_tissue_n20_p05: return 'coordination preserved'
    if r.FDR_FNA < 0.05: return 'coordination attenuated'
    return 'coordination lost'


R['detection'] = R.detected_frac_FNA.map(det_cat)
R['coordination'] = R.apply(coord_cat, axis=1)
R['tech_dependent'] = (R.FDR_FNA < 0.05) & (R['FDR_FNA adj'] >= 0.05)
R['TCGA_confirms_tissue'] = (R['FDR_TCGA adj'] < 0.05)
R.to_csv(f'{OUT}/table_signature_retention.tsv', sep='\t', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200); pd.set_option('display.max_colwidth', 55)
show = ['signature', 'cls', 'n_measured', 'detected_frac_GSE60542', 'detected_frac_FNA', 'coh_GSE60542', 'coh_tissue_n20_p05',
        'coh_FNA', 'FDR_FNA', 'FDR_FNA adj', 'FDR_TCGA adj', 'coord_retention', 'coord_retention_adj', 'retained_of_coexpr', 'r_tech_FNA', 'r_hb_FNA',
        'AUROC_sampled_vs_missed', 'detection', 'coordination']
for t in ['state', 'cell-restricted pathway', 'bulk pathway']:
    print(f'\n==== {t}')
    print(R[R.tier == t].sort_values(['cls', 'coord_retention'])[show].round(2).to_string(index=False))
print(pd.crosstab([R.tier, R.cls], R.coordination))
print(pd.crosstab([R.tier, R.detection], R.coordination))

# ---------------------------------------------------------------- determinants
det = {}
S = R[R.tier != 'bulk pathway'].copy()
S['cls_'] = S.cls.str.split(' ').str[0]
S['log_abund'] = np.log10(S.abundance_compartment.clip(lower=1e-3))
S['ret'] = S.coord_retention.clip(-0.5, 2)
fit = smf.ols('ret ~ C(cls_, Treatment("Malignant")) + log_abund + median_pct_GSE60542 + blood_gene_frac + r_tech_FNA', data=S.dropna(subset=['ret'])).fit()
det['signature_ols'] = fit.summary().as_text()
print(fit.summary())
kw = stats.kruskal(*[g_.ret.dropna() for _, g_ in S.groupby('cls_')])
det['kruskal_class_retention'] = dict(H=kw.statistic, p=kw.pvalue)
st = S[S.tier == 'state'].dropna(subset=['ret', 'abundance_tumour'])
det['spearman_state_abundance_vs_retention'] = stats.spearmanr(st.abundance_tumour, st.ret)._asdict()
det['spearman_detection_vs_coord_retention'] = stats.spearmanr(S.detected_frac_FNA, S.ret, nan_policy='omit')._asdict()
det['spearman_array_tissue_vs_FNA_excess'] = stats.spearmanr(S.excess_tissue, S.excess_FNA, nan_policy='omit')._asdict()
det['spearman_TCGAadj_vs_array_excess'] = stats.spearmanr(S.excess_TCGAadj, S.excess_tissue, nan_policy='omit')._asdict()
det['technical_axis'] = TECH_INFO
det['FNA_tech_axis_vs_group'] = TECH['FNA'].groupby(fgrp).median().to_dict()
det['FNA_tech_axis_kruskal_p'] = stats.kruskal(*[v_ for _, v_ in TECH['FNA'].groupby(fgrp)]).pvalue
for k_, gs_ in {'thyroid': ['TG', 'TPO', 'PAX8', 'NKX2-1', 'TSHR'], 'immune': ['PTPRC', 'CD3E', 'CD2', 'CD52', 'CORO1A'],
                'fibroblast': ['COL1A1', 'COL1A2', 'COL3A1', 'DCN', 'LUM', 'SPARC'], 'haemoglobin': HB}.items():
    det[f'r_tech_FNA_{k_}'] = float(stats.spearmanr(RK['FNA'][[x for x in gs_ if x in U]].mean(1), TECH['FNA'])[0])
    det[f'r_tech_TCGA_{k_}'] = float(stats.spearmanr(RK['TCGA'][[x for x in gs_ if x in U]].mean(1), TECH['TCGA'])[0])
pd.DataFrame({'tech_axis': TECH['FNA'], 'group': fgrp}).to_csv(f'{OUT}/fna_technical_axis.tsv', sep='\t')
# gene level: what determines FNA detection loss (platform-matched delta)?
Gu = GL.drop_duplicates('gene').copy()
Gu['cls_'] = Gu.cls.str.split(' ').str[0]
fit2 = smf.ols('dz_vs_array ~ C(cls_, Treatment("Malignant")) + pct_GSE60542 + blood_gene', data=Gu).fit()
det['gene_ols_dz_vs_array'] = fit2.summary().as_text(); print(fit2.summary())
fit3 = smf.logit('retained ~ C(cls_, Treatment("Malignant")) + pct_GSE60542 + blood_gene',
                 data=GL[GL.coexpr_tissue].drop_duplicates('gene').assign(retained=lambda d: d.retained.astype(int),
                                                                          cls_=lambda d: d.cls.str.split(' ').str[0])).fit(disp=0)
det['gene_logit_retained_given_tissue_coexpr'] = fit3.summary().as_text(); print(fit3.summary())
# immediate-early / ex vivo stress genes
IEG = [x for x in ['FOS', 'FOSB', 'JUN', 'JUNB', 'EGR1', 'EGR2', 'EGR3', 'ATF3', 'NR4A1', 'NR4A2', 'IER2', 'IER3', 'DUSP1',
                   'ZFP36', 'KLF2', 'KLF4', 'KLF6', 'HSPA1A', 'HSPA1B', 'CYR61', 'CCN1', 'CCN2', 'PPP1R15A', 'GADD45B'] if x in U]
ieg = pd.DataFrame({'pct_TCGA': P['TCGA'][IEG], 'pct_GSE60542': P['GSE60542'][IEG], 'pct_FNA': P['FNA'][IEG],
                    'dz_vs_array': dz_arr[IEG], 'dz_vs_seq': dz_seq[IEG]})
ieg.to_csv(f'{OUT}/table_immediate_early_genes.tsv', sep='\t')
det['IEG_median_dz_vs_array'] = float(ieg.dz_vs_array.median()); det['IEG_median_dz_vs_seq'] = float(ieg.dz_vs_seq.median())
det['IEG_coh'] = {k: coh(k, IEG) for k in ['TCGA', 'GSE60542', 'FNA']}
print(ieg.round(2))
# blood admixture overall
det['HB_index_genes'] = HB
det['HB_median_pct'] = {k: float(P[k][HB].median()) for k in ['TCGA', 'GSE60542', 'FNA']}
json.dump(det, open(f'{OUT}/determinants.json', 'w'), indent=1, default=str)

# compartment-level summary
comp_sum = S.groupby('cls').agg(n=('signature', 'size'), detected_frac_FNA=('detected_frac_FNA', 'median'),
                                detected_frac_array=('detected_frac_GSE60542', 'median'),
                                coord_retention=('coord_retention', 'median'),
                                retained_of_coexpr=('retained_of_coexpr', 'median'),
                                preserved=('coordination', lambda s: (s == 'coordination preserved').sum()),
                                attenuated=('coordination', lambda s: (s == 'coordination attenuated').sum()),
                                lost=('coordination', lambda s: (s == 'coordination lost').sum()),
                                not_in_tissue=('coordination', lambda s: (s == 'not coordinated in tissue').sum()),
                                coord_retention_adj=('coord_retention_adj', 'median'), r_tech_FNA=('r_tech_FNA', 'median'),
                                tech_dependent=('tech_dependent', 'sum'),
                                r_hb_FNA=('r_hb_FNA', 'median'), r_hb_TCGA=('r_hb_TCGA', 'median'),
                                abundance=('abundance_compartment', 'median'))
comp_sum.to_csv(f'{OUT}/table_compartment_summary.tsv', sep='\t'); print(comp_sum.round(2).to_string())

# ---------------------------------------------------------------- final FNA readout class (states + restricted pathways)
def readout(r):
    if r.coordination == 'not coordinated in tissue': return 'not coordinated in tissue'
    if r.coordination == 'coordination lost': return 'lost in FNA'
    if abs(r.r_tech_FNA) >= 0.6: return 'coherent only along technical background axis'
    if abs(r.r_hb_FNA) >= 0.6: return 'coherent but blood-confounded'
    return 'retained, lesion/tissue-derived'


R['FNA_readout'] = R.apply(readout, axis=1)
R.loc[R.tier == 'bulk pathway', 'FNA_readout'] = R.loc[R.tier == 'bulk pathway'].apply(readout, axis=1)
R.to_csv(f'{OUT}/table_signature_retention.tsv', sep='\t', index=False)
ORDER = list(CCOL)
RC = {'retained, lesion/tissue-derived': '#1b7837', 'coherent but blood-confounded': '#d6604d',
      'coherent only along technical background axis': '#f4a582', 'lost in FNA': '#4d4d4d', 'not coordinated in tissue': '#dddddd'}

# ---------------------------------------------------------------- figures
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False})
ORDER = list(CCOL)
# A: per-signature detection and coordination (states + restricted pathways)
S = R[R.tier != 'bulk pathway'].copy()
S['o'] = S.cls.map({c: i for i, c in enumerate(ORDER)})
S = S.sort_values(['o', 'tier', 'coord_retention'], ascending=[True, False, False]).reset_index(drop=True)
y = (np.arange(len(S)) + 1.6 * (S.o.rank(method='dense').values)).astype(float)
YL = (y.max() + 1, -0.5)
fig, axes = plt.subplots(1, 3, figsize=(13, 0.17 * len(S) + 2.4), gridspec_kw={'width_ratios': [1.0, 1.6, 0.8], 'wspace': 0.05})
ax = axes[0]
ax.barh(y + 0.2, S.detected_frac_GSE60542, 0.4, color='#bbbbbb', label='tissue (array, GSE60542)')
ax.barh(y - 0.2, S.detected_frac_FNA, 0.4, color=[CCOL[c] for c in S.cls], label='FNA')
ax.set_yticks(y); ax.set_yticklabels([('◆ ' if t != 'state' else '') + s[:52] for s, t in zip(S.signature, S.tier)], fontsize=6)
ax.set_ylim(*YL); ax.set_xlim(0, 1.05); ax.axvline(0.7, ls=':', c='grey', lw=0.6); ax.axvline(0.4, ls=':', c='grey', lw=0.6)
ax.set_xlabel('fraction of genes detected\n(within-sample percentile ≥25)'); ax.set_title('DETECTION', fontsize=8, loc='left')
ax.legend(fontsize=5.5, loc='lower right')
ax = axes[1]
for (i, r), yi in zip(S.iterrows(), y):
    i = yi
    ax.hlines(i, r.coh_tissue_n20_p05, r.coh_tissue_n20_p95, color='#9ecae1', lw=3)
    ax.scatter(r.null_FNA, i, marker='|', c='k', s=25, lw=0.8)
    ax.scatter(r['coh_FNA adj'], i, marker='x', c='grey', s=10, lw=0.7, zorder=3)
    sig = r.FDR_FNA < 0.05
    ax.scatter(r.coh_FNA, i, c=CCOL[r.cls] if sig else 'white', edgecolor=CCOL[r.cls], s=22, lw=0.9, zorder=4)
ax.set_yticks([]); ax.set_ylim(*YL); ax.axvline(0, c='lightgrey', lw=0.6)
ax.set_xlabel('coherence (mean pairwise Spearman)'); ax.set_title('COORDINATION', fontsize=8, loc='left')
ax.legend(handles=[Line2D([], [], c='#9ecae1', lw=3, label='resected tumour on array (GSE60542), 5–95% of random n=20 subsets'),
                   Line2D([], [], marker='x', ls='', c='grey', label='FNA after removing the technical background axis'),
                   Line2D([], [], marker='o', ls='', c='k', label='FNA (n=20), filled = FDR<0.05 vs matched random genes'),
                   Line2D([], [], marker='|', ls='', c='k', label='FNA, expression-matched random gene sets')],
          fontsize=5.5, loc='lower right')
ax = axes[2]
catc = RC
ax.barh(y, S.retained_of_coexpr.fillna(0), color=[catc[c] for c in S.FNA_readout])
ax.set_yticks([]); ax.set_ylim(*YL); ax.set_xlim(0, 1.05)
ax.set_xlabel('share of tissue-co-expressed genes\nretained in FNA (detected + co-expressed)')
ax.set_title('GENE-LEVEL RETENTION', fontsize=8, loc='left')
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=l) for l, c in catc.items()], fontsize=5.5, loc='lower right',
          title='bar colour = FNA readout class', title_fontsize=5.5)
for c in ORDER:
    m = (S.cls == c).values
    if m.any(): axes[0].text(-0.02, y[m].min() - 1.0, c, transform=axes[0].get_yaxis_transform(), ha='right', va='center', fontsize=7.5, fontweight='bold', color=CCOL[c])
fig.suptitle('Retention of single-cell states and cell-restricted pathways (◆) in FNA versus resected tumour', fontsize=9, x=0.01, y=0.995, ha='left')
fig.subplots_adjust(left=0.27, right=0.99, top=0.955, bottom=0.07)
fig.savefig(f'{OUT}/fig4a_state_retention_overview.png', dpi=200); plt.close(fig)

# B: detection vs coordination are different axes
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
ax = axes[0]
for c in ORDER:
    d = S[S.cls == c]
    ax.scatter(d.detected_frac_FNA, d.coord_retention.clip(-0.5, 2), c=CCOL[c], s=np.where(d.tier == 'state', 26, 40),
               marker='o', edgecolor='k', lw=0.3, label=c)
for r in S.itertuples():
    if r.tier == 'state' and (r.coord_retention < 0.3 or r.detected_frac_FNA < 0.62):
        ax.annotate(r.signature.split(' (')[0][:26], (r.detected_frac_FNA, np.clip(r.coord_retention, -0.5, 2)), fontsize=5, xytext=(2, 2), textcoords='offset points')
ax.axhline(1, ls=':', c='grey', lw=0.6); ax.axhline(0, c='lightgrey', lw=0.6)
rho = stats.spearmanr(S.detected_frac_FNA, S.coord_retention, nan_policy='omit')
ax.set_xlabel('fraction of genes detected in FNA'); ax.set_ylabel('coordination retained in FNA\n(excess coherence FNA ÷ array tissue n=20)')
ax.set_title(f'Detection ≠ coordination (Spearman ρ={rho[0]:.2f}, p={rho[1]:.2f})', fontsize=8); ax.legend(fontsize=5.5)
ax = axes[1]
for c in ORDER:
    d = S[S.cls == c]
    ax.scatter(d.excess_tissue, d.excess_FNA, c=CCOL[c], s=26, edgecolor='k', lw=0.3)
for r in S.itertuples():
    if r.tier == 'state' and abs(r.excess_FNA - r.excess_tissue) > 0.25:
        ax.annotate(r.signature.split(' (')[0][:24], (r.excess_tissue, r.excess_FNA), fontsize=5, xytext=(2, 2), textcoords='offset points')
lim = [min(S.excess_tissue.min(), S.excess_FNA.min()) - 0.03, max(S.excess_tissue.max(), S.excess_FNA.max()) + 0.03]
ax.plot(lim, lim, c='lightgrey', lw=0.7)
rho = stats.spearmanr(S.excess_tissue, S.excess_FNA, nan_policy='omit')
ax.set_xlabel('excess coherence, resected tumour on array (GSE60542, n=20 subsets)'); ax.set_ylabel('excess coherence, FNA (array)')
ax.set_title(f'Same platform class, different specimen (ρ={rho[0]:.2f})', fontsize=8)
ax = axes[2]
Gu = GL.drop_duplicates('gene')
for c in ORDER:
    d = Gu[Gu.cls == c]
    ax.scatter(d.pct_GSE60542, d.pct_FNA, c=CCOL[c], s=5, alpha=0.6, lw=0)
ax.plot([0, 100], [0, 100], c='lightgrey', lw=0.7); ax.axhline(25, ls=':', c='grey', lw=0.6)
ax.set_xlabel('expression percentile, resected tumour (array)'); ax.set_ylabel('expression percentile, FNA')
ax.set_title('Gene detection: FNA vs tissue on array', fontsize=8)
fig.tight_layout(); fig.savefig(f'{OUT}/fig4b_detection_vs_coordination.png', dpi=200); plt.close(fig)

# C: determinants
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
ax = axes[0]
d = [S[S.cls == c].coord_retention_adj.dropna().clip(-0.5, 2.5) for c in ORDER]
kw_adj = stats.kruskal(*[v_ for v_ in d])
SHORT = ['Malignant', 'Stroma', 'Endothelium', 'Myeloid', 'Lymphoid']
bp = ax.boxplot(d, patch_artist=True, widths=0.6, showfliers=False)
for p_, c in zip(bp['boxes'], ORDER): p_.set_facecolor(CCOL[c]); p_.set_alpha(0.5)
for i, v in enumerate(d): ax.scatter(np.full(len(v), i + 1) + rng.uniform(-0.15, 0.15, len(v)), v, s=8, c='k')
ax.set_xticklabels(SHORT, fontsize=6.5); ax.axhline(1, ls=':', c='grey', lw=0.6)
ax.set_ylabel('coordination retained (FNA ÷ array tissue),\nafter removing FNA background axis')
ax.set_title(f'Coordination by compartment (Kruskal p={kw_adj.pvalue:.3f})', fontsize=8)
ax = axes[1]
d = [Gu[Gu.cls == c].dz_vs_array.dropna() for c in ORDER]
bp = ax.boxplot(d, patch_artist=True, widths=0.6, showfliers=False)
for p_, c in zip(bp['boxes'], ORDER): p_.set_facecolor(CCOL[c]); p_.set_alpha(0.5)
ax.axhline(0, c='grey', lw=0.6); ax.set_xticklabels(SHORT, fontsize=6.5)
ax.set_ylabel('FNA − array tissue expression percentile (robust z)'); ax.set_title('Gene detection shift by host compartment', fontsize=8)
ax = axes[2]
st = S[S.tier == 'state']
for c in ORDER:
    dd = st[st.cls == c]
    ax.scatter(dd.abundance_tumour * 100, dd.coord_retention.clip(-0.5, 2), c=CCOL[c], s=22, edgecolor='k', lw=0.3)
ax.set_xscale('log'); ax.axhline(1, ls=':', c='grey', lw=0.6)
rr = det['spearman_state_abundance_vs_retention']
ax.set_xlabel('state abundance in resected tumour (% of all cells, scRNA)'); ax.set_ylabel('coordination retained')
ax.set_title(f'Abundance (ρ={rr["statistic"]:.2f}, p={rr["pvalue"]:.2f})', fontsize=8)
ax = axes[3]
for c in ORDER:
    dd = S[S.cls == c]
    ax.scatter(dd.r_tech_FNA, dd.r_hb_FNA, c=CCOL[c], s=22, edgecolor='k', lw=0.3)
for r in S.itertuples():
    if r.tier == 'state' and (r.r_hb_FNA > 0.64 or r.r_tech_FNA > 0.8):
        ax.annotate(r.signature.split(' (')[0][:22], (r.r_tech_FNA, r.r_hb_FNA), fontsize=5, xytext=(2, 2), textcoords='offset points')
ax.axhline(0, c='lightgrey', lw=0.6); ax.axvline(0, c='lightgrey', lw=0.6)
ax.set_xlabel('FNA: score correlation with technical background axis'); ax.set_ylabel('FNA: score correlation with haemoglobin index')
ax.set_title('Technical axes in FNA', fontsize=8)
fig.tight_layout(); fig.savefig(f'{OUT}/fig4c_determinants.png', dpi=200); plt.close(fig)

# D: bulk pathways
Bp = R[R.tier == 'bulk pathway'].copy()
fig, ax = plt.subplots(figsize=(6.5, 5.2))
for c in ORDER:
    d = Bp[Bp.cls == c]
    ax.scatter(d.excess_tissue, d.excess_FNA, c=CCOL[c], s=24, edgecolor='k', lw=0.3, label=c)
for r in Bp.itertuples():
    ax.annotate(r.signature.replace(' (bulk)', '').replace('HM ', '')[:24], (r.excess_tissue, r.excess_FNA), fontsize=4.5, xytext=(2, 1), textcoords='offset points')
lim = [-0.1, max(Bp.excess_FNA.max(), Bp.excess_tissue.max()) + 0.05]
ax.plot(lim, lim, c='lightgrey', lw=0.7); ax.axhline(0, c='lightgrey', lw=0.6)
ax.set_xlabel('excess coherence in resected tumour (array, GSE60542, n=20 subsets)'); ax.set_ylabel('excess coherence in FNA')
ax.set_title('Bulk pathways (Hallmarks + thyroid sets), coloured by compartment with highest scRNA expression', fontsize=7)
ax.legend(fontsize=5.5); fig.tight_layout(); fig.savefig(f'{OUT}/fig4d_bulk_pathways.png', dpi=200); plt.close(fig)
print('done')

S = R[R.tier == 'state']
ct = pd.crosstab(S.cls, S.FNA_readout).reindex(index=ORDER, columns=list(RC), fill_value=0)
ct.to_csv(f'{OUT}/table_readout_by_compartment.tsv', sep='\t'); print(ct)
print(S[['signature', 'tier', 'cls', 'FNA_readout']].sort_values(['cls', 'FNA_readout']).to_string(index=False))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={'width_ratios': [1, 1.25]})
ax = axes[0]; left = np.zeros(len(ct))
for c in RC:
    ax.barh(range(len(ct)), ct[c], left=left, color=RC[c], label=c); left += ct[c].values
ax.set_yticks(range(len(ct))); ax.set_yticklabels(ct.index); ax.invert_yaxis()
ax.set_xlabel(f'number of single-cell states (of {len(SS)})'); ax.legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
ax.set_title(f'What an FNA transcriptome reads out: {len(SS)} single-cell states by compartment', fontsize=8, loc='left')
ax = axes[1]
for c in ORDER:
    d = S[S.cls == c]
    ax.scatter(d.r_tech_FNA, d.AUROC_sampled_vs_missed, c=CCOL[c], s=24, edgecolor='k', lw=0.3, label=c)
for r in S.itertuples():
    if r.tier == 'state' and (r.AUROC_sampled_vs_missed > 0.9 or r.AUROC_sampled_vs_missed < 0.22):
        ax.annotate(r.signature.split(' (')[0][:26], (r.r_tech_FNA, r.AUROC_sampled_vs_missed), fontsize=5, xytext=(2, 2), textcoords='offset points')
ax.axhline(0.5, ls=':', c='grey', lw=0.6); ax.axvline(0.6, ls=':', c='grey', lw=0.6)
ax.set_xlabel('FNA: correlation with technical background axis'); ax.set_ylabel('AUROC, cancer nodule sampled vs missed (n=8 vs 6)')
ax.set_title('Lesion specificity: malignant states rise when the needle hits the cancer;\nblood-type immune states rise when it misses', fontsize=8, loc='left')
ax.legend(fontsize=5.5, loc='lower left')
fig.tight_layout(); fig.savefig(f'{OUT}/fig4e_readout_classes.png', dpi=200); plt.close(fig)
