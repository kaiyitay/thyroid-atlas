"""Robustness of the across-state relationship, and its compatibility with a subtype-only model.

C2  Bootstrap over TCGA patients, recomputing BOTH the state-N1 associations and the state-subtype
    correlations in each resample, giving a confidence interval for the across-state correlation.
    Repeated within compartments, within state families, over the specifically recovered states, and
    with patient-level pseudobulk signatures.
C3  Subtype-only parametric bootstrap. A model containing the subtype score and the clinical covariates,
    with no cellular signature, is fitted; nodal outcomes are then simulated from its fitted patient
    probabilities while the expression matrix, signatures and covariates are held fixed. The whole
    state-association and subtype-adjustment pipeline is rerun on each simulated outcome. This asks
    whether a world in which subtype alone drives nodal status would show the breadth of cellular
    associations we observe. It is a statement about model compatibility, not causation.

Output: results/v4_correlation/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, fit_logit, fdr

OUT = f'{ROOT}/results/v4_correlation'
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get('V4_N_BOOT', '500'))
N_SIM = int(os.environ.get('V4_N_SIM', '500'))
ENDPOINT = os.environ.get('V4_ENDPOINT', 'N1_strict')
SUBTYPE_NAME = os.environ.get('V4_SUBTYPE', 'published BRS')
rng = np.random.default_rng(SEED)

T = TCGA()
idx = T.Et.index
pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUBTYPE = {'published BRS': pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(idx),
           'rBRS': pd.read_csv(f'{ROOT}/results/v3_invasion/brs_validation/rbrs_variants_per_patient.tsv',
                               sep='\t', index_col=0)['rBRS_71'].reindex(idx)}
score = SUBTYPE[SUBTYPE_NAME]
y = T.nodal[ENDPOINT]
POP = T.population(ENDPOINT, score.rename('subtype'))
sd = lambda s: s / s.std()
print(f'endpoint {ENDPOINT}, subtype {SUBTYPE_NAME}: n={len(POP)}, N1={int(y.reindex(POP).sum())}')

ann = pd.read_csv(f'{ROOT}/results/v3_states/annotation/state_annotation.tsv', sep='\t',
                  keep_default_na=False).set_index('state')
S5d = pd.read_csv(f'{ROOT}/results/v3_figures/supp_tables/tsv/Table_S5d.tsv', sep='\t')
_spec_ids = set(S5d.loc[S5d.recovered_specific.astype(str) == 'True', 'state'])
# T.states are named '<id> (markers)'; Table S5d holds the bare id
sid = lambda k: k.split(' ')[0]
SPECIFIC = {k for k in T.states if sid(k) in _spec_ids}
print(f'specifically recovered states (current external cohort): {len(SPECIFIC)}')
print('NOTE: the external cohort still contains the five duplicated GSE148673 libraries identified in '
      'sample_provenance; this list is recomputed in stage E.')

# map state -> family / compartment group
FAM = {k: (ann.family.get(sid(k), '') or f'{T.cmp[k]} (unassigned)') for k in T.states}
GROUP = {}
for k in T.states:
    c = T.cmp[k]
    GROUP[k] = ('malignant' if c == 'Malignant thyrocyte'
                else 'stromal' if c in ('Fibroblast', 'Pericyte/SMC')
                else 'endothelial' if c == 'Endothelial'
                else 'immune')


# ---------------------------------------------------------------- shared machinery
def logors(yy, pop, states, Smat):
    out = {}
    cov = T.COV.reindex(pop)
    for k in states:
        f, _ = fit_logit(yy, pd.concat([cov, sd(Smat[k].reindex(pop)).rename('x')], axis=1))
        out[k] = f.params['x'] if f is not None else np.nan
    return pd.Series(out)


def state_subtype_r(pop, states, Smat, sc):
    return pd.Series({k: stats.spearmanr(Smat[k].reindex(pop), sc.reindex(pop),
                                         nan_policy='omit')[0] for k in states})


def across(lo, r):
    ok = lo.notna() & r.notna()
    if ok.sum() < 5:
        return np.nan
    return float(stats.spearmanr(lo[ok], r[ok])[0])


# ---------------------------------------------------------------- observed values
OBS_LO = logors(y.reindex(POP), POP, T.states, T.S)
OBS_R = state_subtype_r(POP, T.states, T.S, score)
obs_all = across(OBS_LO, OBS_R)
print(f'\nobserved across-state rho: {obs_all:.4f}')

# why the value differs from the originally reported -0.94: endpoint or subtype measure?
dec = []
for ep in ['N1', 'N1_strict']:
    for sn, scx in SUBTYPE.items():
        pp = T.population(ep, scx.rename('subtype'))
        lo = logors(T.nodal[ep].reindex(pp), pp, T.states, T.S)
        rr = state_subtype_r(pp, T.states, T.S, scx)
        dec.append(dict(endpoint=ep, subtype_measure=sn, n=len(pp),
                        n_pos=int(T.nodal[ep].reindex(pp).sum()), across_state_rho=across(lo, rr)))
DEC = pd.DataFrame(dec)
DEC.to_csv(f'{OUT}/table_across_state_decomposition.tsv', sep='\t', index=False)
print('\n=== across-state rho by endpoint and subtype measure ===')
print(DEC.round(4).to_string(index=False))

subsets = {'all states': T.states,
           'malignant': [k for k in T.states if GROUP[k] == 'malignant'],
           'stromal': [k for k in T.states if GROUP[k] == 'stromal'],
           'immune': [k for k in T.states if GROUP[k] == 'immune'],
           'endothelial': [k for k in T.states if GROUP[k] == 'endothelial'],
           'specifically recovered': [k for k in T.states if k in SPECIFIC]}

# ---------------------------------------------------------------- C2a. bootstrap over patients
pos = np.arange(len(POP))
boot = {name: [] for name in subsets}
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
    for name, ks in subsets.items():
        boot[name].append(across(lo[ks], rr[ks]))
BOOT = pd.DataFrame(boot)
BOOT.to_csv(f'{OUT}/table_bootstrap_across_state.tsv', sep='\t', index=False)
rows = []
for name, ks in subsets.items():
    v = BOOT[name].dropna()
    rows.append(dict(subset=name, n_states=len(ks), observed=across(OBS_LO[ks], OBS_R[ks]),
                     boot_mean=float(v.mean()), lo95=float(v.quantile(.025)),
                     hi95=float(v.quantile(.975)), n_boot=len(v)))
B2 = pd.DataFrame(rows)
B2.to_csv(f'{OUT}/table_across_state_by_subset.tsv', sep='\t', index=False)
print(f'\n=== C2. across-state correlation, bootstrap over patients ({N_BOOT} resamples) ===')
print(B2.round(4).to_string(index=False))

# ---------------------------------------------------------------- C2b. state families
fam_rows = []
for f_, ks in pd.Series(FAM).groupby(pd.Series(FAM)).groups.items():
    ks = [k for k in ks if k in T.states]
    if len(ks) >= 5:
        fam_rows.append(dict(family=f_, n_states=len(ks),
                             across_state_rho=across(OBS_LO[ks], OBS_R[ks])))
# and one value per family, using the family's median log OR and median correlation
famlo = pd.Series(FAM).groupby(pd.Series(FAM)).apply(lambda s: OBS_LO.reindex(s.index).median())
famr = pd.Series(FAM).groupby(pd.Series(FAM)).apply(lambda s: OBS_R.reindex(s.index).median())
ok = famlo.notna() & famr.notna()
FAMROW = dict(family='ACROSS FAMILIES (median per family)', n_states=int(ok.sum()),
              across_state_rho=float(stats.spearmanr(famlo[ok], famr[ok])[0]))
FAMD = pd.DataFrame(fam_rows + [FAMROW])
FAMD.to_csv(f'{OUT}/table_across_state_by_family.tsv', sep='\t', index=False)
print('\n=== C2. by state family ===')
print(FAMD.round(4).to_string(index=False))

# ---------------------------------------------------------------- C2c. pseudobulk signatures
try:
    Tp = TCGA(signature_set='pseudobulk')
    common = [k for k in Tp.states if k in T.states]
    lo_p = logors(y.reindex(POP), POP, common, Tp.S)
    r_p = state_subtype_r(POP, common, Tp.S, score)
    PB = dict(signature_set='patient-level pseudobulk', n_states=len(common),
              across_state_rho=across(lo_p, r_p),
              r_logOR_with_cell_level=float(stats.spearmanr(
                  lo_p.reindex(common), OBS_LO.reindex(common), nan_policy='omit')[0]))
except Exception as e:
    PB = dict(signature_set='patient-level pseudobulk', error=str(e))
print('\n=== C2. with patient-level pseudobulk signatures ===')
print(json.dumps(PB, indent=1))

# ---------------------------------------------------------------- C3. subtype-only simulation
yy = y.reindex(POP)
cov = T.COV.reindex(POP)
scp = sd(score.reindex(POP)).rename('subtype')
f_null, d_null = fit_logit(yy, pd.concat([cov, scp], axis=1))
p_hat = pd.Series(f_null.predict(), index=d_null.index)
print(f'\n=== C3. subtype-only parametric bootstrap ({N_SIM} simulations) ===')
print(f'generating model: {ENDPOINT} ~ subtype + covariates, no cellular signature; '
      f'subtype OR {np.exp(f_null.params["subtype"]):.3f} per SD, n={len(d_null)}')

SPOP = d_null.index
cov_s = T.COV.reindex(SPOP)
sc_s = sd(score.reindex(SPOP)).rename('subtype')
Sx = {k: sd(T.S[k].reindex(SPOP)).rename('x') for k in T.states}
MIN_LOGOR = 0.10

sim = []
for s in range(N_SIM):
    ysim = pd.Series((rng.random(len(SPOP)) < p_hat.values).astype(float), index=SPOP)
    if ysim.nunique() < 2:
        continue
    lo, pv, lo_a, pv_a = {}, {}, {}, {}
    for k in T.states:
        f0, _ = fit_logit(ysim, pd.concat([cov_s, Sx[k]], axis=1))
        f1, _ = fit_logit(ysim, pd.concat([cov_s, sc_s, Sx[k]], axis=1))
        lo[k] = f0.params['x'] if f0 is not None else np.nan
        pv[k] = f0.pvalues['x'] if f0 is not None else np.nan
        lo_a[k] = f1.params['x'] if f1 is not None else np.nan
        pv_a[k] = f1.pvalues['x'] if f1 is not None else np.nan
    lo, pv = pd.Series(lo), pd.Series(pv)
    lo_a, pv_a = pd.Series(lo_a), pd.Series(pv_a)
    q, qa = fdr(pv), fdr(pv_a)
    r = state_subtype_r(SPOP, T.states, T.S, score)      # fixed across simulations
    big = lo.abs() >= MIN_LOGOR
    att = 100 * (1 - lo_a[big] / lo[big])
    sim.append(dict(
        across_state_rho=across(lo, r),
        n_base_significant=int(np.nansum(q < 0.05)),
        n_adjusted_significant=int(np.nansum(qa < 0.05)),
        median_abs_logOR=float(lo.abs().median()),
        max_abs_logOR=float(lo.abs().max()),
        median_attenuation_pct=float(att.median()) if len(att) else np.nan,
        max_abs_residual_logOR=float(lo_a.abs().max()),
        min_adjusted_p=float(np.nanmin(pv_a)),
    ))
SIM = pd.DataFrame(sim)
SIM.to_csv(f'{OUT}/table_subtype_only_simulations.tsv', sep='\t', index=False)

# observed counterparts, on the same population
ATT = pd.read_csv(f'{ROOT}/results/v4_attenuation/table_attenuation_all_states.tsv',
                  sep='\t', index_col=0)
A = ATT[(ATT.endpoint == ENDPOINT) & (ATT.subtype_measure == SUBTYPE_NAME)]
observed = dict(
    across_state_rho=obs_all,
    n_base_significant=int((A.FDR_base < 0.05).sum()),
    n_adjusted_significant=int((A.FDR_adj < 0.05).sum()),
    median_abs_logOR=float(A.logOR_base.abs().median()),
    max_abs_logOR=float(A.logOR_base.abs().max()),
    median_attenuation_pct=float(A[A.FDR_base < 0.05].relative_attenuation_pct.median()),
    max_abs_residual_logOR=float(A.logOR_adj.abs().max()),
    min_adjusted_p=float(A.p_adj.min()),
)
cmp_rows = []
for k, v in observed.items():
    col = SIM[k].dropna()
    if not len(col):
        continue
    cmp_rows.append(dict(statistic=k, observed=v, sim_mean=float(col.mean()),
                         sim_lo95=float(col.quantile(.025)), sim_hi95=float(col.quantile(.975)),
                         pct_sims_at_least_as_extreme_high=float((col >= v).mean()),
                         pct_sims_at_least_as_extreme_low=float((col <= v).mean()),
                         compatible=bool(col.quantile(.025) <= v <= col.quantile(.975))))
CMP = pd.DataFrame(cmp_rows)
CMP.to_csv(f'{OUT}/table_subtype_only_comparison.tsv', sep='\t', index=False)
print(CMP.round(4).to_string(index=False))

summary = dict(
    endpoint=ENDPOINT, subtype_measure=SUBTYPE_NAME, n=int(len(POP)), n_boot=N_BOOT, n_sim=len(SIM),
    observed_across_state_rho=obs_all,
    bootstrap_by_subset={r.subset: dict(n_states=int(r.n_states), observed=round(r.observed, 4),
                                        lo95=round(r.lo95, 4), hi95=round(r.hi95, 4))
                         for r in B2.itertuples()},
    by_family=FAMD.round(4).to_dict('records'),
    pseudobulk=PB,
    subtype_only_simulation={r.statistic: dict(observed=round(float(r.observed), 4),
                                               sim_mean=round(float(r.sim_mean), 4),
                                               sim_lo95=round(float(r.sim_lo95), 4),
                                               sim_hi95=round(float(r.sim_hi95), 4),
                                               compatible=bool(r.compatible))
                             for r in CMP.itertuples()},
)
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary written ===')
