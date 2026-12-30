"""Put discovery and replication on the same footing, and project subtype into the cohorts.

An adjusted logistic model in TCGA and an unadjusted Mann-Whitney AUROC in the replication cohorts
estimate different things, so every cohort is analysed here with the same estimands:
  unadjusted AUROC | unadjusted logistic (OR per SD) | logistic adjusted for the covariates all
  three cohorts share (age, sex) | and, in TCGA only, the full multivariable and subtype-adjusted
  models.

The frozen replication set is preserved: the 60 signatures (47 states + 13 cell-restricted pathways)
that reached FDR < 0.05 for N1 in the original TCGA analysis, taken from the existing replication
table. Anything derived under the revised endpoint is reported separately and labelled exploratory.

The subtype score is projected into both external cohorts with a FIXED gene set and procedure: the
71 genes and the BRAF / RAS centroids derived in TCGA (brs_validation), applied to within-cohort
z-scores. Absolute scores are not compared across platforms; distributions, variances, agreement
with available mutation calls and relationships with the state signatures are.

Output: results/v4_replication/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import ROOT, SEED, fit_logit, fdr, zscore, score_signature

OUT = f'{ROOT}/results/v4_replication'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)
from utils.replication_cohorts import load_replication_cohorts

R_ = load_replication_cohorts(verbose=True)
T, REP, FROZEN, TCGA_DIR = R_.T, R_.REP, R_.FROZEN, R_.TCGA_DIR
COHORTS, SHARED = R_.COHORTS, R_.SHARED
E60, y60, c60, E153, y153, c153 = R_.E60, R_.y60, R_.c60, R_.E153, R_.y153, R_.c153

# ---------------------------------------------------------------- harmonised estimands
rows = []
for cname, (E, y, clin) in COHORTS.items():
    for s in FROZEN:
        sc, ng = score_signature(E, T.sigs[s])
        d = pd.concat([y.rename('y'), (sc / sc.std()).rename('x'), clin], axis=1).dropna(
            subset=['y', 'x'])
        if d.y.nunique() < 2 or len(d) < 8:
            continue
        r = dict(cohort=cname, signature=s, kind=T.kind.get(s, ''), compartment=T.cmp.get(s, ''),
                 n=len(d), n_pos=int(d.y.sum()), n_genes=ng,
                 genes_available_pct=100 * ng / len(T.sigs[s]),
                 AUROC=float(roc_auc_score(d.y, d.x)), tcga_direction=float(TCGA_DIR[s]))
        f, _ = fit_logit(d.y, d[['x']])
        if f is not None:
            ci = f.conf_int().loc['x']
            r.update(OR_unadj=float(np.exp(f.params['x'])), lo_unadj=float(np.exp(ci[0])),
                     hi_unadj=float(np.exp(ci[1])), p_unadj=float(f.pvalues['x']))
        cols = [c for c in SHARED if c in d.columns]
        f, _ = fit_logit(d.y, d[['x'] + cols])
        if f is not None:
            ci = f.conf_int().loc['x']
            r.update(OR_shared=float(np.exp(f.params['x'])), lo_shared=float(np.exp(ci[0])),
                     hi_shared=float(np.exp(ci[1])), p_shared=float(f.pvalues['x']))
        if cname.startswith('TCGA'):
            f, _ = fit_logit(d.y, d[['x'] + [c for c in T.COV.columns if c in d.columns]])
            if f is not None:
                r.update(OR_full=float(np.exp(f.params['x'])), p_full=float(f.pvalues['x']))
        rows.append(r)
H = pd.DataFrame(rows)
for c in H.cohort.unique():
    for tag in ('unadj', 'shared', 'full'):
        col = f'p_{tag}'
        if col in H.columns:
            m = (H.cohort == c) & H[col].notna()
            if m.sum():
                H.loc[m, f'FDR_{tag}'] = fdr(H.loc[m, col])
H['signed_AUROC_shift'] = (H.AUROC - 0.5) * H.tcga_direction
H['same_direction_as_TCGA'] = H.signed_AUROC_shift > 0
H.to_csv(f'{OUT}/table_harmonised_per_signature.tsv', sep='\t', index=False)

agg = H.groupby('cohort').agg(
    n_signatures=('signature', 'size'), n=('n', 'first'), n_pos=('n_pos', 'first'),
    median_AUROC=('AUROC', 'median'),
    mean_signed_AUROC_shift=('signed_AUROC_shift', 'mean'),
    frac_same_direction=('same_direction_as_TCGA', 'mean'),
    median_OR_unadj=('OR_unadj', 'median'),
    n_sig_unadj=('FDR_unadj', lambda s: int((s < 0.05).sum())),
    n_sig_shared=('FDR_shared', lambda s: int((s < 0.05).sum())),
    median_gene_coverage=('genes_available_pct', 'median')).reset_index()
agg.to_csv(f'{OUT}/table_harmonised_summary.tsv', sep='\t', index=False)
print('\n=== harmonised estimands over the frozen replication set ===')
print(agg.round(3).to_string(index=False))

# CI for the mean signed shift, and permutation tests
NPERM = int(os.environ.get('V4_NPERM', '10000'))
perm_rows = []
for cname, (E, y, clin) in COHORTS.items():
    sub = H[H.cohort == cname]
    if not len(sub):
        continue
    SC = pd.DataFrame({s: score_signature(E, T.sigs[s])[0] for s in sub.signature})
    yy = y.reindex(SC.index).dropna()
    SC = SC.reindex(yy.index)
    obs = float(sub.signed_AUROC_shift.mean())
    # bootstrap over patients for the CI
    bs = []
    for _ in range(1000):
        take = yy.index[rng.choice(len(yy), len(yy), replace=True)]
        if yy.loc[take].nunique() < 2:
            continue
        v = [(roc_auc_score(yy.loc[take], SC[s].loc[take]) - 0.5) * TCGA_DIR[s]
             for s in sub.signature]
        bs.append(np.mean(v))
    # permutation of the outcome keeps the correlation between signatures
    pr = []
    for _ in range(NPERM // 10):
        yp = pd.Series(rng.permutation(yy.values), index=yy.index)
        v = [(roc_auc_score(yp, SC[s]) - 0.5) * TCGA_DIR[s] for s in sub.signature]
        pr.append(np.mean(v))
    pr = np.array(pr)
    perm_rows.append(dict(cohort=cname, n_signatures=len(sub), observed_mean_shift=obs,
                          boot_lo95=float(np.quantile(bs, .025)), boot_hi95=float(np.quantile(bs, .975)),
                          p_one_sided_same_direction=float((pr >= obs).mean()),
                          p_two_sided=float((np.abs(pr) >= abs(obs)).mean()),
                          n_permutations=len(pr)))
PERM = pd.DataFrame(perm_rows)
PERM.to_csv(f'{OUT}/table_signed_shift_tests.tsv', sep='\t', index=False)
print('\n=== mean signed AUROC shift, with CI and patient-level permutation tests ===')
print(PERM.round(4).to_string(index=False))

# concordance by compartment, and against discovery strength
conc = H[H.cohort.isin(['GSE60542', 'GSE153659'])].groupby(['cohort', 'compartment']).agg(
    n=('signature', 'size'), frac_same_direction=('same_direction_as_TCGA', 'mean'),
    mean_shift=('signed_AUROC_shift', 'mean')).reset_index()
conc.to_csv(f'{OUT}/table_concordance_by_compartment.tsv', sep='\t', index=False)
print('\n=== concordance by compartment ===')
print(conc.round(3).to_string(index=False))

strength = []
for cname in ['GSE60542', 'GSE153659']:
    sub = H[H.cohort == cname].set_index('signature')
    tc = REP.set_index('signature').reindex(sub.index)
    sr = stats.spearmanr(np.log(tc.TCGA_OR_N1.astype(float)).abs(), sub.signed_AUROC_shift,
                         nan_policy='omit')
    strength.append(dict(cohort=cname, n=len(sub), spearman_discovery_strength_vs_shift=float(sr[0]),
                         p=float(sr[1])))
ST = pd.DataFrame(strength)
ST.to_csv(f'{OUT}/table_strength_vs_discrepancy.tsv', sep='\t', index=False)
print('\n=== do the strongest discovery associations show the largest discrepancies? ===')
print(ST.round(4).to_string(index=False))

# ---------------------------------------------------------------- subtype projection
DEF = pd.read_csv(f'{ROOT}/results/v3_invasion/brs_validation/rbrs_definition.tsv', sep='\t')


def project_subtype(E, label):
    g = [x for x in DEF.gene if x in E.columns]
    cov = 100 * len(g) / len(DEF)
    sub = DEF.set_index('gene').loc[g]
    Z = zscore(E[g])
    cB, cR = sub.centroid_BRAF_V600E.values, sub.centroid_RAS.values
    rB = np.array([np.corrcoef(r, cB)[0, 1] for r in Z.values])
    rR = np.array([np.corrcoef(r, cR)[0, 1] for r in Z.values])
    s = pd.Series((rR - rB) / 2, index=E.index, name='subtype')
    return s, dict(cohort=label, genes_available=len(g), gene_coverage_pct=cov,
                   mean=float(s.mean()), sd=float(s.std()),
                   iqr=float(s.quantile(.75) - s.quantile(.25)),
                   pct_BRAF_like_by_sign=float(100 * (s < 0).mean()))


PROJ, pstats = {}, []
for cname, E in [('TCGA', T.Et), ('GSE60542', E60), ('GSE153659', E153)]:
    s, d = project_subtype(E, cname)
    PROJ[cname] = s
    pstats.append(d)
PS = pd.DataFrame(pstats)
PS.to_csv(f'{OUT}/table_subtype_projection.tsv', sep='\t', index=False)
print('\n=== fixed subtype score projected into each cohort ===')
print('(absolute values are not comparable across platforms; spread and relationships are)')
print(PS.round(3).to_string(index=False))

# N0 vs N1 subtype score, and state-subtype relationships, per cohort
pr2 = []
for cname, (E, y, clin) in [('TCGA (N1_strict)', COHORTS['TCGA (N1_strict)']),
                            ('GSE60542', COHORTS['GSE60542']), ('GSE153659', COHORTS['GSE153659'])]:
    key = 'TCGA' if cname.startswith('TCGA') else cname
    s = PROJ[key].reindex(E.index)
    d = pd.concat([y.rename('y'), s], axis=1).dropna()
    if d.y.nunique() < 2:
        continue
    pr2.append(dict(cohort=cname, n=len(d), n_N1=int(d.y.sum()),
                    mean_N0=float(d.subtype[d.y == 0].mean()), mean_N1=float(d.subtype[d.y == 1].mean()),
                    AUROC_subtype_for_N1=float(roc_auc_score(d.y, -d.subtype)),
                    p_mannwhitney=float(stats.mannwhitneyu(d.subtype[d.y == 1],
                                                           d.subtype[d.y == 0]).pvalue)))
P2 = pd.DataFrame(pr2)
P2.to_csv(f'{OUT}/table_subtype_vs_nodal_by_cohort.tsv', sep='\t', index=False)
print('\n=== subtype score vs nodal status in each cohort ===')
print('(AUROC is oriented so that > 0.5 means BRAF-like tumours are more often N1)')
print(P2.round(4).to_string(index=False))

# are the same programmes BRAF-like in the external cohorts?
sr = []
for cname, E in [('TCGA', T.Et), ('GSE60542', E60), ('GSE153659', E153)]:
    s = PROJ[cname]
    r = {}
    for k in T.states:
        sc = score_signature(E, T.sigs[k])[0]
        if sc.notna().sum() > 10:
            r[k] = stats.spearmanr(sc, s.reindex(sc.index), nan_policy='omit')[0]
    sr.append(pd.Series(r, name=cname))
SR = pd.concat(sr, axis=1)
SR.to_csv(f'{OUT}/table_state_subtype_correlation_by_cohort.tsv', sep='\t')
cc = []
for c in ['GSE60542', 'GSE153659']:
    ok = SR.TCGA.notna() & SR[c].notna()
    cc.append(dict(cohort=c, n_states=int(ok.sum()),
                   spearman_vs_TCGA=float(stats.spearmanr(SR.TCGA[ok], SR[c][ok])[0]),
                   frac_same_sign=float((np.sign(SR.TCGA[ok]) == np.sign(SR[c][ok])).mean())))
CC = pd.DataFrame(cc)
CC.to_csv(f'{OUT}/table_state_subtype_concordance.tsv', sep='\t', index=False)
print('\n=== are the same states BRAF-like externally as in TCGA? ===')
print(CC.round(4).to_string(index=False))

summary = dict(
    frozen_replication_set=len(FROZEN),
    harmonised=agg.round(4).to_dict('records'),
    signed_shift_tests=PERM.round(4).to_dict('records'),
    strength_vs_discrepancy=ST.round(4).to_dict('records'),
    subtype_projection=PS.round(3).to_dict('records'),
    subtype_vs_nodal=P2.round(4).to_dict('records'),
    state_subtype_concordance=CC.round(4).to_dict('records'),
)
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary written ===')
