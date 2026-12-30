"""The across-state statistic on the DEDUPLICATED specifically recovered states.

The across-state relationship, computed over the specifically validated programmes rather than over
all 103 states.

There is a mismatch that has to be fixed before that number can move. The subset statistic in
across_state_bootstrap reads `recovered_specific` from Table_S5d, which was computed on the external cohort BEFORE the
five duplicated GSE148673 libraries were removed; that list holds 45 states, and across_state_bootstrap says so in a
comment. The manuscript's headline figure is 43, from the deduplicated recomputation in
results/v4_external_dedup/specificity/. Promoting the 45-state value into the main text would put a
number there that contradicts the abstract.

This script recomputes the across-state relationship on the deduplicated 43, under the primary
configuration (N1_strict, published BRS) and under the three alternatives, with the same patient
bootstrap. Both lists are reported side by side so the change is visible rather than silent.

Output: results/v5_recovered/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, fit_logit

OUT = f'{ROOT}/results/v5_recovered'
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get('V5_N_BOOT', '500'))
rng = np.random.default_rng(SEED)
T = TCGA()
idx = T.Et.index
sd = lambda s: s / s.std()

pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUBTYPE = {'published BRS': pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(idx),
           'rBRS': pd.read_csv(f'{ROOT}/results/v3_invasion/brs_validation/rbrs_variants_per_patient.tsv',
                               sep='\t', index_col=0)['rBRS_71'].reindex(idx)}

# ---------------------------------------------------------------- the two recovery lists
sid = lambda k: k.split(' ')[0]
S5d = pd.read_csv(f'{ROOT}/results/v3_figures/supp_tables/tsv/Table_S5d.tsv', sep='\t')
PRE = {k for k in T.states if sid(k) in
       set(S5d.loc[S5d.recovered_specific.astype(str) == 'True', 'state'])}
DD = pd.read_csv(f'{ROOT}/results/v4_external_dedup/specificity/table_external_specificity.tsv', sep='\t')
POST = {k for k in T.states if sid(k) in
        set(DD.loc[DD.recovered_specific.astype(str) == 'True', 'state'])}
print(f'specifically recovered, before deduplication : {len(PRE)} states (Table S5d)')
print(f'specifically recovered, after  deduplication : {len(POST)} states (v4_external_dedup)')
print(f'  dropped by deduplication: {sorted(sid(k) for k in PRE - POST)}')
print(f'  gained by deduplication : {sorted(sid(k) for k in POST - PRE)}')

SUBSETS = {'specifically recovered (pre-dedup, 45)': sorted(PRE),
           'specifically recovered (deduplicated)': sorted(POST),
           'all states': list(T.states)}

# ---------------------------------------------------------------- machinery (as across_state_bootstrap)
def across(lo, r):
    ok = lo.notna() & r.notna()
    return float(stats.spearmanr(lo[ok], r[ok])[0]) if ok.sum() >= 5 else np.nan


def observed(endpoint, subtype_name):
    score = SUBTYPE[subtype_name]
    y = T.nodal[endpoint]
    pop = T.population(endpoint, score.rename('subtype'))
    yy = y.reindex(pop)
    cov = T.COV.reindex(pop)
    lo, rr = {}, {}
    for k in T.states:
        x = sd(T.S[k].reindex(pop)).rename('x')
        f, _ = fit_logit(yy, pd.concat([cov, x], axis=1))
        lo[k] = f.params['x'] if f is not None else np.nan
        rr[k] = stats.spearmanr(T.S[k].reindex(pop), score.reindex(pop), nan_policy='omit')[0]
    return pd.Series(lo), pd.Series(rr), pop, yy


# ---------------------------------------------------------------- all four configurations
rows = []
for ep in ['N1', 'N1_strict']:
    for sn in SUBTYPE:
        LO, RR, pop, yy = observed(ep, sn)
        for name, ks in SUBSETS.items():
            rows.append(dict(endpoint=ep, subtype_measure=sn, subset=name, n_states=len(ks),
                             n=len(pop), n_pos=int(yy.sum()),
                             across_state_rho=across(LO[ks], RR[ks])))
CFG = pd.DataFrame(rows)
CFG.to_csv(f'{OUT}/table_across_state_recovered_configurations.tsv', sep='\t', index=False)
print('\n=== across-state rho by configuration and recovery list ===')
print(CFG.pivot_table(index=['endpoint', 'subtype_measure'], columns='subset',
                      values='across_state_rho').round(4).to_string())

# ---------------------------------------------------------------- patient bootstrap, primary config
ENDPOINT, SUBTYPE_NAME = 'N1_strict', 'published BRS'
score = SUBTYPE[SUBTYPE_NAME]
y = T.nodal[ENDPOINT]
POP = T.population(ENDPOINT, score.rename('subtype'))
OBS_LO, OBS_R, _, yy = observed(ENDPOINT, SUBTYPE_NAME)
print(f'\nprimary configuration: {ENDPOINT}, {SUBTYPE_NAME}; n={len(POP)}, N1={int(yy.sum())}')

pos = np.arange(len(POP))
boot = {name: [] for name in SUBSETS}
for b in range(N_BOOT):
    take = POP[rng.choice(pos, len(pos), replace=True)]
    yb = y.reindex(take).reset_index(drop=True)
    cov = T.COV.reindex(take).reset_index(drop=True)
    scb = sd(score.reindex(take)).reset_index(drop=True)
    lo, rr = {}, {}
    for k in T.states:
        xb = sd(T.S[k].reindex(take)).reset_index(drop=True).rename('x')
        f, _ = fit_logit(yb, pd.concat([cov, xb], axis=1))
        lo[k] = f.params['x'] if f is not None else np.nan
        rr[k] = stats.spearmanr(xb, scb, nan_policy='omit')[0]
    lo, rr = pd.Series(lo), pd.Series(rr)
    for name, ks in SUBSETS.items():
        boot[name].append(across(lo[ks], rr[ks]))

B = pd.DataFrame(boot)
B.to_csv(f'{OUT}/table_bootstrap_draws.tsv', sep='\t', index=False)
summ = []
for name, ks in SUBSETS.items():
    v = B[name].dropna()
    summ.append(dict(subset=name, n_states=len(ks), observed=across(OBS_LO[ks], OBS_R[ks]),
                     boot_mean=float(v.mean()), lo95=float(v.quantile(.025)),
                     hi95=float(v.quantile(.975)), n_boot=len(v)))
SUM = pd.DataFrame(summ)
SUM.to_csv(f'{OUT}/table_across_state_by_recovery_list.tsv', sep='\t', index=False)
print(f'\n=== across-state correlation, patient bootstrap ({N_BOOT} resamples) ===')
print(SUM.round(4).to_string(index=False))

json.dump(dict(seed=SEED, n_boot=N_BOOT, endpoint=ENDPOINT, subtype_measure=SUBTYPE_NAME,
               n_pre_dedup=len(PRE), n_post_dedup=len(POST),
               dropped=sorted(sid(k) for k in PRE - POST),
               gained=sorted(sid(k) for k in POST - PRE),
               by_recovery_list=SUM.round(4).to_dict('records'),
               configurations=CFG.round(4).to_dict('records')),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print(f'\nwritten to {OUT}')
