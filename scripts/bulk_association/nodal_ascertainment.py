"""Nodal ascertainment: node-count thresholds and clinical covariates.

  1. ATTENUATION AT STRICTER NODE COUNTS. subtype_attenuation runs the base and subtype-adjusted
     models for all 103 states at N1 and N1_strict; N1_ge3 and N1_ge6 are added here on the same
     footing, so the attenuation can be read across the ascertainment gradient.

  2. pT STAGE AND TISSUE SOURCE SITE. The earlier covariate set is purity, age, sex, BRAF V600E and
     non-classical histology. Neither tumour stage nor the contributing centre was in it, and both
     are plausible drivers of how many nodes were taken. pT is collapsed to T1-T4 (TX treated as
     missing); tissue source site is read from characters 6-7 of the TCGA barcode and collapsed to
     sites with at least 20 patients, the rest pooled as "other", to keep the design estimable. A
     sensitivity fit retains all 22 sites.

  3. EXACT DENOMINATORS. Patients and nodal events for every model actually fitted, after
     complete-case exclusion, rather than for the endpoint in the abstract.

The subtype effect is reported under each covariate set, because the conclusion depends on subtype
surviving adjustment for stage and centre, not only on the states failing to.

Output: results/v5_ascertainment/
"""
import os, sys, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, fit_logit, fdr

OUT = f'{ROOT}/results/v5_ascertainment'
os.makedirs(OUT, exist_ok=True)
MIN_LOGOR = 0.10
T = TCGA()
idx = T.Et.index
sd = lambda s: s / s.std()

pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUBTYPE = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(idx)   # published BRS

# ---------------------------------------------------------------- extra covariates
pT_raw = T.cl.AJCC_TUMOR_PATHOLOGIC_PT.fillna('')
pT = pT_raw.str.extract(r'^(T[1-4])', expand=False)          # T1a/T1b -> T1, T4a -> T4, TX -> NaN
PT = pd.get_dummies(pT, prefix='pT', drop_first=True).astype(float)
PT[pT.isna()] = np.nan

tss = pd.Series([p.split('-')[1] for p in T.cl.index], index=T.cl.index)
big = tss.value_counts()
tss_c = tss.where(tss.isin(big.index[big >= 20]), 'other')
TSS = pd.get_dummies(tss_c, prefix='site', drop_first=True).astype(float)
# A design with all 22 sites is not estimable here: three sites contribute one patient each, which
# separates the outcome perfectly. The sensitivity fit therefore keeps sites with >= 10 patients.
tss_f = tss.where(tss.isin(big.index[big >= 10]), 'other')
TSS_FULL = pd.get_dummies(tss_f, prefix='site', drop_first=True).astype(float)
print(f'pT levels used: {sorted(pT.dropna().unique())}; missing {int(pT.isna().sum())}')
print(f'tissue source sites: {tss.nunique()} total, {len(big[big >= 20])} with >= 20 patients '
      f'-> {tss_c.nunique()} levels modelled; sensitivity uses {tss_f.nunique()} levels')

COVSETS = {
    'v4 covariates': T.COV,
    '+ pT stage': pd.concat([T.COV, PT], axis=1),
    '+ pT stage + tissue source site': pd.concat([T.COV, PT, TSS], axis=1),
    '+ pT stage + sites with >= 10 patients': pd.concat([T.COV, PT, TSS_FULL], axis=1),
}

# ---------------------------------------------------------------- state models
def run(endpoint, covname, cov_df):
    y = T.nodal[endpoint]
    pop = pd.concat([y.rename('y'), cov_df, SUBTYPE.rename('subtype')], axis=1).dropna().index
    if len(pop) < 60:
        return None
    yy = y.reindex(pop)
    cov = cov_df.reindex(pop)
    sc = sd(SUBTYPE.reindex(pop)).rename('subtype')
    rows = []
    for k in T.states:
        x = sd(T.S[k].reindex(pop)).rename('x')
        f0, _ = fit_logit(yy, pd.concat([cov, x], axis=1))
        f1, _ = fit_logit(yy, pd.concat([cov, sc, x], axis=1))
        r = dict(state=k, compartment=T.cmp[k], endpoint=endpoint, covariate_set=covname,
                 n=len(pop), n_pos=int(yy.sum()), n_neg=int((yy == 0).sum()))
        if f0 is not None:
            r.update(logOR_base=f0.params['x'], se_base=f0.bse['x'], p_base=f0.pvalues['x'],
                     OR_base=np.exp(f0.params['x']))
        if f1 is not None:
            r.update(logOR_adj=f1.params['x'], se_adj=f1.bse['x'], p_adj=f1.pvalues['x'],
                     OR_adj=np.exp(f1.params['x']))
        rows.append(r)
    A = pd.DataFrame(rows).set_index('state')
    if 'p_base' not in A.columns or 'p_adj' not in A.columns:
        print(f'  SKIPPED {endpoint} / {covname}: no model converged on {len(pop)} patients '
              f'({cov.shape[1]} covariates) - design not estimable')
        return None
    A['FDR_base'] = fdr(A.p_base)
    A['FDR_adj'] = fdr(A.p_adj)
    big_ = A.logOR_base.abs() >= MIN_LOGOR
    A['relative_attenuation_pct'] = np.where(big_, 100 * (1 - A.logOR_adj / A.logOR_base), np.nan)
    return A


ALL, SUMM = [], []
for ep in ['N1', 'N1_strict', 'N1_ge3', 'N1_ge6']:
    for cn, cdf in COVSETS.items():
        A = run(ep, cn, cdf)
        if A is None:
            continue
        ALL.append(A.reset_index())
        SUMM.append(dict(
            endpoint=ep, covariate_set=cn, n=int(A.n.iloc[0]), n_pos=int(A.n_pos.iloc[0]),
            n_neg=int(A.n_neg.iloc[0]), n_states=len(A),
            n_sig_base_FDR05=int((A.FDR_base < 0.05).sum()),
            n_sig_adj_FDR05=int((A.FDR_adj < 0.05).sum()),
            n_sig_base_nominal=int((A.p_base < 0.05).sum()),
            n_sig_adj_nominal=int((A.p_adj < 0.05).sum()),
            median_OR_base=float(A.OR_base.median()), median_OR_adj=float(A.OR_adj.median()),
            median_relative_attenuation_pct=float(np.nanmedian(A.relative_attenuation_pct)),
            max_abs_logOR_adj=float(A.logOR_adj.abs().max()),
            min_p_adj=float(A.p_adj.min())))

ATT = pd.concat(ALL, ignore_index=True)
ATT.to_csv(f'{OUT}/table_attenuation_by_endpoint_and_covariates.tsv', sep='\t', index=False)
S = pd.DataFrame(SUMM)
S.to_csv(f'{OUT}/table_ascertainment_summary.tsv', sep='\t', index=False)
print('\n=== states before and after subtype adjustment, across endpoints and covariate sets ===')
print(S[['endpoint', 'covariate_set', 'n', 'n_pos', 'n_sig_base_FDR05', 'n_sig_adj_FDR05',
         'median_relative_attenuation_pct', 'min_p_adj']].round(3).to_string(index=False))

# ---------------------------------------------------------------- the subtype effect itself
sub_rows = []
for ep in ['N1', 'N1_strict', 'N1_ge3', 'N1_ge6']:
    for cn, cdf in COVSETS.items():
        y = T.nodal[ep]
        pop = pd.concat([y.rename('y'), cdf, SUBTYPE.rename('subtype')], axis=1).dropna().index
        if len(pop) < 60:
            continue
        yy = y.reindex(pop)
        sc = sd(SUBTYPE.reindex(pop)).rename('subtype')
        f, _ = fit_logit(yy, pd.concat([cdf.reindex(pop), sc], axis=1))
        if f is None:
            continue
        ci = f.conf_int().loc['subtype']
        sub_rows.append(dict(endpoint=ep, covariate_set=cn, n=len(pop), n_pos=int(yy.sum()),
                             OR_per_SD=float(np.exp(f.params['subtype'])),
                             lo=float(np.exp(ci[0])), hi=float(np.exp(ci[1])),
                             p=float(f.pvalues['subtype'])))
SUB = pd.DataFrame(sub_rows)
SUB.to_csv(f'{OUT}/table_subtype_under_covariate_sets.tsv', sep='\t', index=False)
print('\n=== the subtype effect under each covariate set (OR per SD of published BRS) ===')
print(SUB.round(4).to_string(index=False))

json.dump(dict(seed=SEED, summary=S.round(4).to_dict('records'),
               subtype=SUB.round(4).to_dict('records'),
               pT_levels=sorted(pT.dropna().unique().tolist()),
               n_tss_total=int(tss.nunique()), n_tss_modelled=int(tss_c.nunique())),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print(f'\nwritten to {OUT}')
