"""Measurability of the subtype axis in bulk aspirates: BRS and TDS.

The thyroid differentiation score was already assessed in the retention pipeline (retained, coordination preserved); the BRAF-RAS score was
not, so it is done here and TDS is recomputed on the same footing for comparison.

Measurability only. Whether a subtype score can be read out of an aspirate says nothing about whether it
predicts nodal metastasis, and nothing here is to be read that way. Nodal status is not available for
these aspirates in any case.

  1  Gene coverage of each score in the aspirate platform.
  2  Internal coherence against a mean-expression-matched null, the same criterion the state retention
     analysis used.
  3  Independence from the technical background axis and the blood axis, at the same |rho| < 0.6 cut.
  4  A construct check: in tissue, a more RAS-like score goes with a more differentiated tumour. If that
     relationship survives in aspirates, the axis is being measured rather than noise. This is the
     strongest available check, because aspirate genotypes are not available.
  5  Bootstrap over the 20 aspirates, since the cohort is small and the axes are estimated from it.

Output: results/v4_fna_subtype/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, FastScorer

OUT = f'{ROOT}/results/v4_fna_subtype'
os.makedirs(OUT, exist_ok=True)
N_NULL = int(os.environ.get('V4_N_NULL', '1000'))
N_BOOT = int(os.environ.get('V4_N_BOOT', '1000'))
rng = np.random.default_rng(SEED)

TDS = ['DIO1', 'DIO2', 'DUOX1', 'DUOX2', 'FOXE1', 'GLIS3', 'NKX2-1', 'PAX8', 'SLC26A4', 'SLC5A5',
       'SLC5A8', 'TG', 'TPO', 'TSHR', 'THRA', 'THRB']
DEF = pd.read_csv(f'{ROOT}/results/v3_invasion/brs_validation/rbrs_definition.tsv', sep='\t')
BRS_GENES = DEF.gene.tolist()

fna = pd.read_csv(f'{ROOT}/data/processed/emtab16876_fna_gene_rma.tsv.gz', sep='\t', index_col=0).T
sd = pd.read_csv(f'{RAW}/E-MTAB-16876/E-MTAB-16876.sdrf.txt', sep='\t').set_index('Assay Name').loc[fna.index]
grp = pd.Series(np.where(sd['Characteristics[disease]'] == 'thyroid cancer',
                         np.where(sd['Characteristics[nodule_punctured]'] == 'yes', 'sampled', 'missed'),
                         'benign'), index=fna.index)
TECH = pd.read_csv(f'{ROOT}/results/v3_fna/retention/fna_technical_axis.tsv',
                   sep='\t', index_col=0).tech_axis.reindex(fna.index).astype(float)
HB = [g for g in ['HBB', 'HBA1', 'HBA2', 'HBD', 'ALAS2'] if g in fna.columns]
BLOOD = fna[HB].mean(1) if HB else pd.Series(np.nan, index=fna.index)
print(f'aspirates {len(fna)} ({grp.value_counts().to_dict()}), genes {fna.shape[1]}')

T = TCGA()
Ft = FastScorer(T.Et)
Ff = FastScorer(fna)


def brs_project(scorer, index):
    """The published two-centroid construction, applied with the fixed TCGA centroids."""
    g = [x for x in BRS_GENES if x in scorer.gix]
    sub = DEF.set_index('gene').loc[g]
    Z = scorer.Z[:, [scorer.gix[x] for x in g]]
    cB, cR = sub.centroid_BRAF_V600E.values, sub.centroid_RAS.values
    rB = np.array([np.corrcoef(r, cB)[0, 1] for r in Z])
    rR = np.array([np.corrcoef(r, cR)[0, 1] for r in Z])
    return pd.Series((rR - rB) / 2, index=index), len(g)


SCORES = {}
for label, scorer, idx in [('TCGA', Ft, T.Et.index), ('FNA', Ff, fna.index)]:
    b, nb = brs_project(scorer, idx)
    t = pd.Series(scorer.score(scorer.cols(TDS)), index=idx)
    SCORES[label] = dict(BRS=b, TDS=t, n_brs=nb, n_tds=len(scorer.cols(TDS)))

# ---------------------------------------------------------------- 1. coverage
cov = pd.DataFrame([
    dict(score='BRAF-RAS score (reconstructed, 71 genes)', genes_defined=len(BRS_GENES),
         genes_in_TCGA=SCORES['TCGA']['n_brs'], genes_in_aspirates=SCORES['FNA']['n_brs'],
         coverage_pct=round(100 * SCORES['FNA']['n_brs'] / len(BRS_GENES), 1)),
    dict(score='Thyroid differentiation score (16 genes)', genes_defined=len(TDS),
         genes_in_TCGA=SCORES['TCGA']['n_tds'], genes_in_aspirates=SCORES['FNA']['n_tds'],
         coverage_pct=round(100 * SCORES['FNA']['n_tds'] / len(TDS), 1))])
cov.to_csv(f'{OUT}/table_coverage.tsv', sep='\t', index=False)
print('\n=== 1. gene coverage ===')
print(cov.to_string(index=False))

# ---------------------------------------------------------------- 2. coherence vs matched null
mu = fna.mean()
order = np.argsort(mu.values)
rank = np.empty(len(mu), int)
rank[order] = np.arange(len(mu))


def matched_null(cols, n):
    out = []
    for _ in range(n):
        pick = []
        for c in cols:
            lo = max(0, rank[c] - 250)
            hi = min(len(mu) - 1, rank[c] + 250)
            pick.append(order[rng.integers(lo, hi + 1)])
        out.append(Ff.coherence(pick))
    return np.array(out)


rows = []
for label, genes in [('BRAF-RAS score', BRS_GENES), ('Thyroid differentiation score', TDS)]:
    cols = Ff.cols(genes)
    obs = Ff.coherence(cols)
    nl = matched_null(cols, N_NULL)
    sc = SCORES['FNA']['BRS'] if label.startswith('BRAF') else SCORES['FNA']['TDS']
    rt = stats.spearmanr(sc, TECH, nan_policy='omit')
    rb = stats.spearmanr(sc, BLOOD, nan_policy='omit')
    rows.append(dict(score=label, n_genes=len(cols), coherence=obs,
                     null_median=float(np.median(nl)), null_p95=float(np.quantile(nl, .95)),
                     p_vs_null=float((1 + (nl >= obs).sum()) / (1 + N_NULL)),
                     coherent_beyond_null=bool(obs > np.quantile(nl, .95)),
                     rho_technical_axis=float(rt[0]), rho_blood_axis=float(rb[0]),
                     independent_of_axes=bool(abs(rt[0]) < 0.6 and abs(rb[0]) < 0.6)))
CO = pd.DataFrame(rows)
CO.to_csv(f'{OUT}/table_coherence_and_axes.tsv', sep='\t', index=False)
print(f'\n=== 2-3. coherence against a matched null ({N_NULL} sets) and axis independence ===')
print(CO.round(4).to_string(index=False))
print('A score counts as measurable if it is coherent beyond the null AND independent of both axes,')
print('the same rule applied to the 103 states.')

# ---------------------------------------------------------------- 4. construct check
print('\n=== 4. construct check: does the BRS-TDS relationship survive in aspirates? ===')
cr = []
for label in ['TCGA', 'FNA']:
    b, t = SCORES[label]['BRS'], SCORES[label]['TDS']
    r = stats.spearmanr(b, t, nan_policy='omit')
    cr.append(dict(cohort=label, n=int(b.notna().sum()), spearman_BRS_vs_TDS=float(r[0]),
                   p=float(r[1])))
for g in ['benign', 'missed', 'sampled']:
    m = grp == g
    if m.sum() >= 5:
        r = stats.spearmanr(SCORES['FNA']['BRS'][m], SCORES['FNA']['TDS'][m], nan_policy='omit')
        cr.append(dict(cohort=f'FNA, {g} only', n=int(m.sum()),
                       spearman_BRS_vs_TDS=float(r[0]), p=float(r[1])))
CR = pd.DataFrame(cr)
CR.to_csv(f'{OUT}/table_construct_check.tsv', sep='\t', index=False)

# Per-sample scores, so Fig. 7b can show the relationship itself rather than its correlation
# coefficient. Nothing above is changed by this.
ps = []
for label in ['TCGA', 'FNA']:
    b, t = SCORES[label]['BRS'], SCORES[label]['TDS']
    g = grp.reindex(b.index) if label == 'FNA' else pd.Series('tissue', index=b.index)
    ps.append(pd.DataFrame(dict(cohort=label, sample=b.index.astype(str),
                                group=g.values, BRS=b.values, TDS=t.values)))
pd.concat(ps, ignore_index=True).to_csv(f'{OUT}/table_per_sample_scores.tsv', sep='\t', index=False)
print(f'per-sample BRS/TDS written: {sum(len(x) for x in ps)} rows')
print('A positive correlation is expected: a more RAS-like score goes with a more differentiated tumour.')
print(CR.round(4).to_string(index=False))

# distribution of the projected score, for description only
dist = []
for g in ['benign', 'missed', 'sampled']:
    m = grp == g
    if m.sum():
        dist.append(dict(group=g, n=int(m.sum()),
                         BRS_mean=float(SCORES['FNA']['BRS'][m].mean()),
                         BRS_sd=float(SCORES['FNA']['BRS'][m].std()),
                         TDS_mean=float(SCORES['FNA']['TDS'][m].mean()),
                         TDS_sd=float(SCORES['FNA']['TDS'][m].std())))
DI = pd.DataFrame(dist)
DI.to_csv(f'{OUT}/table_score_distribution.tsv', sep='\t', index=False)
print('\n=== projected score by aspirate group (description only; absolute values are not comparable '
      'with tissue) ===')
print(DI.round(4).to_string(index=False))

# ---------------------------------------------------------------- 5. bootstrap
print(f'\n=== 5. bootstrap over the {len(fna)} aspirates ({N_BOOT} resamples) ===')
AXv, BLv = np.nan_to_num(TECH.values), np.nan_to_num(BLOOD.values)
boot = {}
for label, genes in [('BRAF-RAS score', BRS_GENES), ('Thyroid differentiation score', TDS)]:
    cols = Ff.cols(genes)
    sc = (SCORES['FNA']['BRS'] if label.startswith('BRAF') else SCORES['FNA']['TDS']).values
    ok_ax, ok_coh, rhos = 0, 0, []
    null_p95 = CO.set_index('score').loc[label, 'null_p95']
    for _ in range(N_BOOT):
        take = rng.choice(len(fna), len(fna), replace=True)
        s, a, bl = sc[take], AXv[take], BLv[take]
        if np.std(s) == 0 or np.std(a) == 0:
            continue
        rt = abs(stats.spearmanr(s, a)[0])
        rb = abs(stats.spearmanr(s, bl)[0]) if np.std(bl) > 0 else 0.0
        if np.isfinite(rt) and rt < 0.6 and (not np.isfinite(rb) or rb < 0.6):
            ok_ax += 1
        c = Ff.coherence(cols, rows=take)
        if np.isfinite(c) and c > null_p95:
            ok_coh += 1
        rhos.append(stats.spearmanr(s, (SCORES['FNA']['TDS'].values[take]
                                        if label.startswith('BRAF')
                                        else SCORES['FNA']['BRS'].values[take]))[0])
    boot[label] = dict(axis_independent_frequency=ok_ax / N_BOOT,
                       coherent_beyond_null_frequency=ok_coh / N_BOOT,
                       median_BRS_TDS_rho=float(np.nanmedian(rhos)),
                       BRS_TDS_rho_lo=float(np.nanpercentile(rhos, 2.5)),
                       BRS_TDS_rho_hi=float(np.nanpercentile(rhos, 97.5)))
BO = pd.DataFrame(boot).T.reset_index().rename(columns={'index': 'score'})
BO.to_csv(f'{OUT}/table_bootstrap.tsv', sep='\t', index=False)
print(BO.round(4).to_string(index=False))

json.dump(dict(coverage=cov.to_dict('records'),
               coherence_and_axes=CO.round(4).to_dict('records'),
               construct_check=CR.round(4).to_dict('records'),
               distribution=DI.round(4).to_dict('records'),
               bootstrap={k: {kk: float(vv) for kk, vv in v.items()} for k, v in boot.items()},
               caveat='Measurability only. These aspirates have no nodal outcome, and nothing here '
                      'supports any claim that a measurable subtype score predicts nodal metastasis.'),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary written ===')
