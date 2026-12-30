"""Validate the reconstructed BRAF-RAS score (rBRS) against the published TCGA score.

The published score was obtained from the cBioPortal publication study 'thca_tcga_pub'
(data/raw/TCGA_THCA_pub/, fetched 21 Dec 2026): BRAFV600E_RAF_SCORE is the BRAF-RAS score of Cancer
Genome Atlas Research Network, Cell 2014;159:676-690, with its categorical call (BRAFV600E_RAS), the
published thyroid differentiation score and the published ERK score. No thyroidBRS package exists in
Bioconductor 3.20, so this is the reference used.

A  reconstruct rBRS as in brs_reconstruction (71 genes, published approach) and compare with the
   published BRS: Pearson, Spearman, Lin's concordance, Bland-Altman, categorical concordance
   (kappa), and concordance within BRAF V600E-negative, RAS-mutant and kinase-fusion-positive
   tumours
B  gene-count sensitivity: 25 / 50 / 71 / 100 / 200 genes, each against the published BRS
C  cross-fitted derivation: every patient scored from folds that exclude them (the
   brs_reconstruction leave-one-out covered only the mutant tumours defining the centroids)
D  the published thyroid differentiation score and ERK score against our reconstructions
E  release the genes, centroids and scoring parameters

Output: results/v3_invasion/brs_validation/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED

OUT = f'{ROOT}/results/v3_invasion/brs_validation'
os.makedirs(OUT, exist_ok=True)
T = TCGA()
idx = T.Et.index

# ---------------------------------------------------------------- published reference
pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
BRS_pub = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(idx)
CLS_pub = pub.BRAFV600E_RAS.reindex(idx)
TDS_pub = pd.to_numeric(pub.DIFFERENTIATION_SCORE, errors='coerce').reindex(idx)
ERK_pub = pd.to_numeric(pub.ERK_SCORE, errors='coerce').reindex(idx)
print(f'published BRS available for {BRS_pub.notna().sum()} of {len(idx)} patients with expression')

# ---------------------------------------------------------------- reconstruction (as brs_reconstruction)
isB = pd.Series([p in T.braf for p in idx], index=idx)
isR = pd.Series([p in T.ras for p in idx], index=idx) & ~isB
isF = pd.Series([p in T.fusion for p in idx], index=idx)
expr = T.Et.loc[:, T.Et.mean() >= 1]
print(f'BRAF V600E {int(isB.sum())}, RAS hotspot {int(isR.sum())}, kinase fusion {int(isF.sum())}, '
      f'genes considered {expr.shape[1]}')


def brs_genes(mB, mR, n=71, E=None):
    E = expr if E is None else E
    t = stats.ttest_ind(E[mB], E[mR], equal_var=False).statistic
    return pd.Series(t, index=E.columns).abs().nlargest(n).index


def brs_score(genes, mB, mR, rows, E=None):
    E = expr if E is None else E
    Z = (E[genes] - E[genes].mean()) / E[genes].std()
    cB, cR = Z[mB].mean().values, Z[mR].mean().values
    zr = Z.loc[rows].values
    rB = np.array([np.corrcoef(r, cB)[0, 1] for r in zr])
    rR = np.array([np.corrcoef(r, cR)[0, 1] for r in zr])
    return pd.Series((rR - rB) / 2, index=rows)


G71 = brs_genes(isB, isR, 71)
rBRS = brs_score(G71, isB, isR, idx).rename('rBRS')


# ---------------------------------------------------------------- A. agreement with the published score
def lins_ccc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    return (2 * np.cov(a, b)[0, 1]) / (a.var() + b.var() + (a.mean() - b.mean()) ** 2)


def agree(x, y, label, n_min=10):
    m = x.notna() & y.notna()
    if m.sum() < n_min:
        return dict(subgroup=label, n=int(m.sum()))
    a, b = x[m], y[m]
    return dict(subgroup=label, n=int(m.sum()),
                pearson=float(stats.pearsonr(a, b)[0]), spearman=float(stats.spearmanr(a, b)[0]),
                lins_ccc=float(lins_ccc(a, b)),
                mean_difference=float((a - b).mean()), sd_difference=float((a - b).std()),
                sign_agreement=float((np.sign(a) == np.sign(b)).mean()))


groups = [('all tumours', pd.Series(True, index=idx)),
          ('BRAF V600E', isB), ('BRAF V600E-negative', ~isB),
          ('RAS hotspot', isR), ('kinase fusion', isF),
          ('BRAF V600E-negative, no fusion', ~isB & ~isF)]
AG = pd.DataFrame([agree(rBRS[m], BRS_pub[m], g) for g, m in groups])
AG.to_csv(f'{OUT}/table_rbrs_vs_published.tsv', sep='\t', index=False)
print('\n=== A. reconstructed vs published BRS ===')
print(AG.round(3).to_string(index=False))

# categorical concordance
cls_r = pd.Series(np.where(rBRS < 0, 'Braf-like', 'Ras-like'), index=idx)
m = CLS_pub.notna()
kappa = cohen_kappa_score(CLS_pub[m], cls_r[m])
tab = pd.crosstab(CLS_pub[m].rename('published'), cls_r[m].rename('reconstructed'))
print('\ncategorical concordance (sign of the score):')
print(tab.to_string())
print(f'agreement {np.mean(CLS_pub[m].values == cls_r[m].values):.3f}, Cohen kappa {kappa:.3f}')
tab.to_csv(f'{OUT}/table_categorical_concordance.tsv', sep='\t')

cat_rows = []
for g, mg in groups:
    mm = CLS_pub.notna() & mg
    if mm.sum() >= 10:
        cat_rows.append(dict(subgroup=g, n=int(mm.sum()),
                             agreement=float(np.mean(CLS_pub[mm].values == cls_r[mm].values)),
                             kappa=float(cohen_kappa_score(CLS_pub[mm], cls_r[mm]))
                             if CLS_pub[mm].nunique() > 1 else np.nan,
                             pct_BRAF_like_published=float((CLS_pub[mm] == 'Braf-like').mean()),
                             pct_BRAF_like_reconstructed=float((cls_r[mm] == 'Braf-like').mean())))
CAT = pd.DataFrame(cat_rows)
CAT.to_csv(f'{OUT}/table_categorical_by_subgroup.tsv', sep='\t', index=False)
print(CAT.round(3).to_string(index=False))

# ---------------------------------------------------------------- B. gene-count sensitivity
rows, scores = [], {'rBRS_71': rBRS}
for n in (25, 50, 71, 100, 200):
    g = brs_genes(isB, isR, n)
    s = brs_score(g, isB, isR, idx)
    scores[f'rBRS_{n}'] = s
    a = agree(s, BRS_pub, f'{n} genes')
    a['n_genes'] = n
    a['overlap_with_71'] = len(set(g) & set(G71))
    a['auroc_RAS_vs_BRAF'] = float(stats.mannwhitneyu(s[isR], s[isB]).statistic / (isR.sum() * isB.sum()))
    a['kappa_vs_published'] = float(cohen_kappa_score(
        CLS_pub[CLS_pub.notna()], pd.Series(np.where(s < 0, 'Braf-like', 'Ras-like'),
                                            index=idx)[CLS_pub.notna()]))
    rows.append(a)
GS = pd.DataFrame(rows)
GS.to_csv(f'{OUT}/table_gene_count_sensitivity.tsv', sep='\t', index=False)
print('\n=== B. number of genes used to reconstruct the score ===')
print(GS[['n_genes', 'n', 'pearson', 'spearman', 'lins_ccc', 'sign_agreement',
          'kappa_vs_published', 'auroc_RAS_vs_BRAF', 'overlap_with_71']].round(3).to_string(index=False))

# ---------------------------------------------------------------- C. cross-fitted derivation
lab = pd.Series(np.where(isB, 'B', np.where(isR, 'R', 'other')), index=idx)
cf = pd.Series(np.nan, index=idx)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for tr, te in skf.split(idx, lab):
    tr_i = idx[tr]
    mB = isB.copy() & False
    mR = isR.copy() & False
    mB[tr_i] = isB[tr_i]
    mR[tr_i] = isR[tr_i]
    if mB.sum() < 5 or mR.sum() < 5:
        continue
    g = brs_genes(mB, mR, 71)
    cf[idx[te]] = brs_score(g, mB, mR, idx[te])
scores['rBRS_crossfit'] = cf
CF = pd.DataFrame([agree(cf, BRS_pub, 'cross-fitted (5-fold)'),
                   agree(cf, rBRS, 'cross-fitted vs in-sample rBRS')])
CF.to_csv(f'{OUT}/table_crossfit.tsv', sep='\t', index=False)
print('\n=== C. cross-fitted reconstruction ===')
print(CF.round(3).to_string(index=False))
print(f'cross-fitted AUROC RAS vs BRAF: '
      f'{stats.mannwhitneyu(cf[isR].dropna(), cf[isB].dropna()).statistic / (isR.sum() * isB.sum()):.3f}')

# ---------------------------------------------------------------- D. published TDS and ERK
TDS_rec = T.TDS.reindex(idx)
DS = pd.DataFrame([agree(TDS_rec, TDS_pub, 'thyroid differentiation score'),
                   agree(rBRS, TDS_pub, 'rBRS vs published TDS'),
                   agree(rBRS, ERK_pub, 'rBRS vs published ERK score'),
                   agree(BRS_pub, TDS_pub, 'published BRS vs published TDS')])
DS.to_csv(f'{OUT}/table_other_published_scores.tsv', sep='\t', index=False)
print('\n=== D. published differentiation and ERK scores ===')
print(DS.round(3).to_string(index=False))

# ---------------------------------------------------------------- E. release the definition
Z = (expr[G71] - expr[G71].mean()) / expr[G71].std()
defn = pd.DataFrame({'gene': list(G71),
                     'centroid_BRAF_V600E': Z[isB].mean().reindex(G71).values,
                     'centroid_RAS': Z[isR].mean().reindex(G71).values,
                     'mean_log2TPM1': expr[G71].mean().reindex(G71).values,
                     'sd_log2TPM1': expr[G71].std().reindex(G71).values})
defn.to_csv(f'{OUT}/rbrs_definition.tsv', sep='\t', index=False)
pd.DataFrame(scores).to_csv(f'{OUT}/rbrs_variants_per_patient.tsv', sep='\t')
json.dump(dict(
    transformation='log2(TPM+1), protein-coding genes with mean log2(TPM+1) > 0.5 in the cohort',
    gene_filter='mean log2(TPM+1) >= 1',
    selection='|Welch t| between BRAF V600E and RAS-hotspot tumours, top n genes',
    scoring='per-gene z-score across the cohort, Pearson correlation of each tumour with the BRAF and '
            'RAS centroids, rBRS = (r_RAS - r_BRAF) / 2',
    orientation='negative = BRAF-like, positive = RAS-like (same orientation as the published BRS)',
    n_genes=71, seed=SEED,
), open(f'{OUT}/rbrs_parameters.json', 'w'), indent=1)

summary = dict(
    published_source='cBioPortal thca_tcga_pub BRAFV600E_RAF_SCORE (TCGA 2014, PMID 25417114)',
    thyroidBRS_package_found=False,
    n_published_BRS=int(BRS_pub.notna().sum()),
    n_overlap_with_expression=int((BRS_pub.notna() & rBRS.notna()).sum()),
    pearson_rBRS_vs_published=float(AG.loc[AG.subgroup == 'all tumours', 'pearson'].iloc[0]),
    spearman_rBRS_vs_published=float(AG.loc[AG.subgroup == 'all tumours', 'spearman'].iloc[0]),
    lins_ccc=float(AG.loc[AG.subgroup == 'all tumours', 'lins_ccc'].iloc[0]),
    categorical_agreement=float(np.mean(CLS_pub[m].values == cls_r[m].values)),
    cohen_kappa=float(kappa),
    spearman_BRAF_negative=float(AG.loc[AG.subgroup == 'BRAF V600E-negative', 'spearman'].iloc[0]),
    spearman_RAS=float(AG.loc[AG.subgroup == 'RAS hotspot', 'spearman'].iloc[0]),
    spearman_fusion=float(AG.loc[AG.subgroup == 'kinase fusion', 'spearman'].iloc[0])
    if 'pearson' in AG.columns and AG.loc[AG.subgroup == 'kinase fusion'].get('spearman') is not None else None,
    crossfit_spearman_vs_published=float(CF.loc[0, 'spearman']),
    crossfit_spearman_vs_insample=float(CF.loc[1, 'spearman']),
    gene_count_spearman={int(r.n_genes): round(float(r.spearman), 3) for r in GS.itertuples()},
    published_TDS_vs_reconstructed_spearman=float(DS.loc[0, 'spearman']),
)
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary ===')
print(json.dumps(summary, indent=1))
