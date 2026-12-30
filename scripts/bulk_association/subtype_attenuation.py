"""Effect-size attenuation after adjustment for molecular subtype, for all 103 states.

Loss of statistical significance is not evidence that subtype accounts for an association, so every
state is reported with its effect size before and after adjustment, and the loss of significance is
decomposed into a change in magnitude and a change in uncertainty.

Design:
  * the base and subtype-adjusted models are fitted on exactly the same patients (those with the
    endpoint, all covariates AND the subtype score), so the two columns are comparable;
  * one multiple-testing family of 103 states is used for both models (an earlier base FDR came from
    a 123-signature family and the adjusted FDR from a 103-state family);
  * the published BRS is the primary subtype measure and rBRS the full-cohort sensitivity analysis;
  * both nodal definitions are reported, 'N1' (original) and 'N1_strict' (primary, from
    nodal_endpoint_definition).

Relative attenuation is computed only where the base coefficient is far enough from zero
(|log OR| >= MIN_LOGOR), because a ratio of two near-zero coefficients is meaningless.

Output: results/v4_attenuation/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, fit_logit, fdr

OUT = f'{ROOT}/results/v4_attenuation'
os.makedirs(OUT, exist_ok=True)
MIN_LOGOR = 0.10                 # ~OR 1.105; below this a ratio is not interpretable
N_BOOT = int(os.environ.get('V4_N_BOOT', '1000'))
rng = np.random.default_rng(SEED)
T = TCGA()
idx = T.Et.index

pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUBTYPE = {
    'published BRS': pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(idx),
    'rBRS': pd.read_csv(f'{ROOT}/results/v3_invasion/brs_validation/rbrs_variants_per_patient.tsv',
                        sep='\t', index_col=0)['rBRS_71'].reindex(idx),
}
sd = lambda s: s / s.std()


def run(endpoint, subtype_name):
    """Base and subtype-adjusted models for every state on one common population."""
    score = SUBTYPE[subtype_name]
    y = T.nodal[endpoint]
    pop = T.population(endpoint, score.rename('subtype'))
    yy = y.reindex(pop)
    cov = T.COV.reindex(pop)
    sc = sd(score.reindex(pop)).rename('subtype')
    rows = []
    for k in T.states:
        x = sd(T.S[k].reindex(pop)).rename('x')
        f0, _ = fit_logit(yy, pd.concat([cov, x], axis=1))
        f1, _ = fit_logit(yy, pd.concat([cov, sc, x], axis=1))
        r = dict(state=k, compartment=T.cmp[k], n=len(pop), n_pos=int(yy.sum()))
        if f0 is not None:
            ci = f0.conf_int().loc['x']
            r.update(logOR_base=f0.params['x'], se_base=f0.bse['x'], p_base=f0.pvalues['x'],
                     OR_base=np.exp(f0.params['x']), lo_base=np.exp(ci[0]), hi_base=np.exp(ci[1]))
        if f1 is not None:
            ci = f1.conf_int().loc['x']
            r.update(logOR_adj=f1.params['x'], se_adj=f1.bse['x'], p_adj=f1.pvalues['x'],
                     OR_adj=np.exp(f1.params['x']), lo_adj=np.exp(ci[0]), hi_adj=np.exp(ci[1]),
                     subtype_logOR_in_model=f1.params['subtype'])
            # collinearity between the state score and the subtype score
            d = pd.concat([x, sc], axis=1).dropna()
            r['r_state_subtype'] = float(stats.spearmanr(d.x, d.subtype)[0])
            r['vif_state'] = 1 / (1 - float(stats.pearsonr(d.x, d.subtype)[0]) ** 2)
        rows.append(r)
    A = pd.DataFrame(rows).set_index('state')
    A['FDR_base'] = fdr(A.p_base)
    A['FDR_adj'] = fdr(A.p_adj)
    A['delta_logOR'] = A.logOR_adj - A.logOR_base
    big = A.logOR_base.abs() >= MIN_LOGOR
    A['relative_attenuation_pct'] = np.where(
        big, 100 * (1 - A.logOR_adj / A.logOR_base), np.nan)
    A['delta_se_pct'] = 100 * (A.se_adj / A.se_base - 1)
    A['ci_width_base'] = A.hi_base - A.lo_base
    A['ci_width_adj'] = A.hi_adj - A.lo_adj
    A['ci_width_change_pct'] = 100 * (A.ci_width_adj / A.ci_width_base - 1)
    A['direction_changed'] = np.sign(A.logOR_adj) != np.sign(A.logOR_base)
    # decomposition: what would the adjusted p be if only the coefficient, or only the SE, had changed?
    A['z_base'] = A.logOR_base / A.se_base
    A['z_adj'] = A.logOR_adj / A.se_adj
    A['z_if_only_coef_changed'] = A.logOR_adj / A.se_base
    A['z_if_only_se_changed'] = A.logOR_base / A.se_adj
    A['p_if_only_coef_changed'] = 2 * stats.norm.sf(A.z_if_only_coef_changed.abs())
    A['p_if_only_se_changed'] = 2 * stats.norm.sf(A.z_if_only_se_changed.abs())
    A['endpoint'] = endpoint
    A['subtype_measure'] = subtype_name
    return A


ALL = []
for ep in ['N1', 'N1_strict']:
    for sn in SUBTYPE:
        ALL.append(run(ep, sn))
ATT = pd.concat(ALL)
ATT.to_csv(f'{OUT}/table_attenuation_all_states.tsv', sep='\t')

print('=== analysis sets ===')
print(ATT.groupby(['endpoint', 'subtype_measure'])[['n', 'n_pos']].first().to_string())

# ---------------------------------------------------------------- summary over significant states
rows = []
for (ep, sn), A in ATT.groupby(['endpoint', 'subtype_measure']):
    sig = A[A.FDR_base < 0.05]
    att = sig.relative_attenuation_pct.dropna()
    rows.append(dict(
        endpoint=ep, subtype_measure=sn, n=int(A.n.iloc[0]), n_pos=int(A.n_pos.iloc[0]),
        n_states=len(A),
        base_significant=int((A.FDR_base < 0.05).sum()),
        adjusted_significant=int((A.FDR_adj < 0.05).sum()),
        both_significant=int(((A.FDR_base < 0.05) & (A.FDR_adj < 0.05)).sum()),
        median_abs_OR_base=float(np.exp(sig.logOR_base.abs().median())) if len(sig) else np.nan,
        median_abs_OR_adj=float(np.exp(sig.logOR_adj.abs().median())) if len(sig) else np.nan,
        median_attenuation_pct=float(att.median()) if len(att) else np.nan,
        pct_attenuated_over_50=float(100 * (att > 50).mean()) if len(att) else np.nan,
        pct_attenuated_over_100=float(100 * (att > 100).mean()) if len(att) else np.nan,
        n_direction_changed=int(sig.direction_changed.sum()) if len(sig) else 0,
        median_se_change_pct=float(sig.delta_se_pct.median()) if len(sig) else np.nan,
        median_ci_width_change_pct=float(sig.ci_width_change_pct.median()) if len(sig) else np.nan,
        median_r_state_subtype=float(sig.r_state_subtype.median()) if len(sig) else np.nan,
        max_vif=float(sig.vif_state.max()) if len(sig) else np.nan,
        n_sig_if_only_coef_changed=int((sig.p_if_only_coef_changed < 0.05).sum()) if len(sig) else 0,
        n_sig_if_only_se_changed=int((sig.p_if_only_se_changed < 0.05).sum()) if len(sig) else 0,
    ))
SUM = pd.DataFrame(rows)
SUM.to_csv(f'{OUT}/table_attenuation_summary.tsv', sep='\t', index=False)
print('\n=== attenuation over the states significant in the base model ===')
print(SUM.round(3).to_string(index=False))

# ---------------------------------------------------------------- attenuation by compartment
comp = []
for (ep, sn), A in ATT.groupby(['endpoint', 'subtype_measure']):
    sig = A[A.FDR_base < 0.05]
    for c, g in sig.groupby('compartment'):
        a = g.relative_attenuation_pct.dropna()
        comp.append(dict(endpoint=ep, subtype_measure=sn, compartment=c, n_states=len(g),
                         median_attenuation_pct=float(a.median()) if len(a) else np.nan,
                         median_OR_base=float(np.exp(g.logOR_base.median())),
                         median_OR_adj=float(np.exp(g.logOR_adj.median()))))
COMP = pd.DataFrame(comp)
COMP.to_csv(f'{OUT}/table_attenuation_by_compartment.tsv', sep='\t', index=False)
print('\n=== attenuation by compartment (primary: N1_strict, published BRS) ===')
pc = COMP[(COMP.endpoint == 'N1_strict') & (COMP.subtype_measure == 'published BRS')]
print(pc.round(2).to_string(index=False))

# ---------------------------------------------------------------- bootstrap CI for the attenuation
def boot_attenuation(endpoint, subtype_name, n_boot=N_BOOT):
    score = SUBTYPE[subtype_name]
    y = T.nodal[endpoint]
    pop = T.population(endpoint, score.rename('subtype'))
    A = ATT[(ATT.endpoint == endpoint) & (ATT.subtype_measure == subtype_name)]
    sig = A.index[A.FDR_base < 0.05].tolist()
    if not sig:
        return pd.DataFrame()
    yy, cov = y.reindex(pop), T.COV.reindex(pop)
    sc = sd(score.reindex(pop))
    Sm = T.S.reindex(pop)
    out = []
    pos = np.arange(len(pop))
    for b in range(n_boot):
        take = pop[rng.choice(pos, len(pos), replace=True)]
        yb = yy.loc[take].reset_index(drop=True)
        cb = cov.loc[take].reset_index(drop=True)
        sb = sd(sc.loc[take]).reset_index(drop=True).rename('subtype')
        vals = []
        for k in sig:
            xb = sd(Sm[k].loc[take]).reset_index(drop=True).rename('x')
            f0, _ = fit_logit(yb, pd.concat([cb, xb], axis=1))
            f1, _ = fit_logit(yb, pd.concat([cb, sb, xb], axis=1))
            if f0 is None or f1 is None or abs(f0.params['x']) < MIN_LOGOR:
                continue
            vals.append(100 * (1 - f1.params['x'] / f0.params['x']))
        if vals:
            out.append(np.median(vals))
    v = pd.Series(out)
    return dict(endpoint=endpoint, subtype_measure=subtype_name, n_boot=len(v),
                median_attenuation_pct=float(A[A.FDR_base < 0.05].relative_attenuation_pct.median()),
                boot_mean=float(v.mean()), boot_lo95=float(v.quantile(.025)),
                boot_hi95=float(v.quantile(.975)))


# bootstrapped for the primary configuration and for the original one, not all four (cost)
BOOT_CONFIGS = [('N1_strict', 'published BRS'), ('N1', 'rBRS')]
BOOT = pd.DataFrame([b for b in (boot_attenuation(ep, sn) for ep, sn in BOOT_CONFIGS) if b])
BOOT.to_csv(f'{OUT}/table_attenuation_bootstrap.tsv', sep='\t', index=False)
print(f'\n=== bootstrap of the median attenuation ({N_BOOT} resamples of patients) ===')
print(BOOT.round(2).to_string(index=False))

# ---------------------------------------------------------------- the subtype score's own association
subt = []
for ep in ['N1', 'N1_strict']:
    for sn, score in SUBTYPE.items():
        pop = T.population(ep, score.rename('subtype'))
        f, _ = fit_logit(T.nodal[ep].reindex(pop),
                         pd.concat([T.COV, sd(score).rename('subtype')], axis=1).reindex(pop))
        if f is None:
            continue
        ci = f.conf_int().loc['subtype']
        subt.append(dict(endpoint=ep, subtype_measure=sn, n=len(pop),
                         OR_per_SD=float(np.exp(f.params['subtype'])),
                         lo=float(np.exp(ci[0])), hi=float(np.exp(ci[1])),
                         p=float(f.pvalues['subtype'])))
SUBT = pd.DataFrame(subt)
SUBT.to_csv(f'{OUT}/table_subtype_association.tsv', sep='\t', index=False)
print('\n=== the subtype score itself vs nodal metastasis ===')
print(SUBT.round(4).to_string(index=False))

prim = SUM[(SUM.endpoint == 'N1_strict') & (SUM.subtype_measure == 'published BRS')].iloc[0]
summary = dict(
    primary_endpoint='N1_strict', primary_subtype_measure='published BRS',
    min_logOR_for_ratio=MIN_LOGOR, n_bootstrap=N_BOOT,
    analysis_sets={f'{ep} | {sn}': dict(n=int(g.n.iloc[0]), n_pos=int(g.n_pos.iloc[0]))
                   for (ep, sn), g in ATT.groupby(['endpoint', 'subtype_measure'])},
    primary=dict(base_significant=int(prim.base_significant),
                 adjusted_significant=int(prim.adjusted_significant),
                 median_attenuation_pct=float(prim.median_attenuation_pct),
                 pct_attenuated_over_50=float(prim.pct_attenuated_over_50),
                 n_direction_changed=int(prim.n_direction_changed),
                 median_se_change_pct=float(prim.median_se_change_pct),
                 n_sig_if_only_coef_changed=int(prim.n_sig_if_only_coef_changed),
                 n_sig_if_only_se_changed=int(prim.n_sig_if_only_se_changed)),
    all_configurations=SUM.round(3).to_dict('records'),
    subtype_association=SUBT.round(4).to_dict('records'),
    bootstrap=BOOT.round(2).to_dict('records') if len(BOOT) else [],
)
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary (primary configuration) ===')
print(json.dumps(summary['primary'], indent=1))
