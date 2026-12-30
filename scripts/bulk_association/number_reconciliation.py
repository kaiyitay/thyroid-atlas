"""Reconcile three sets of numbers that differ between analysis runs.

(5) External cohort accounting. The compartment cell counts and the GSE148673 percentages quoted at
    an earlier run came from the ORIGINAL cohort's compartment assignment, while the deduplicated run
    reassigns compartments from a fresh embedding. Both are tabulated here with the excluded-cell total
    reconciled, so the figures in the manuscript cannot be mixed.

(6) One scoring path and one set of configurations. Every across-state correlation is recomputed through
    FastScorer (verified identical to score_signature), so the -0.7802 / -0.7748 discrepancy cannot recur.
    The attenuation denominator and the bootstrap definition are stated and checked against a variant
    that fixes the state set, to show the reported interval does not depend on that choice.

(7) Published BRS versus rBRS on ONE population. The two scores were previously reported on different
    patient sets (279/326 against 360/414), so construction and inclusion were confounded. Here rBRS is
    additionally run on exactly the published-BRS population, which separates the two.

Output: results/v4_reconciliation/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, fit_logit, fdr, FastScorer

OUT = f'{ROOT}/results/v4_reconciliation'
os.makedirs(OUT, exist_ok=True)
MIN_LOGOR = 0.10
N_BOOT = int(os.environ.get('V4_N_BOOT', '1000'))
rng = np.random.default_rng(SEED)
T = TCGA()

pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUBTYPE = {'published BRS': pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(T.Et.index),
           'rBRS': pd.read_csv(f'{ROOT}/results/v3_invasion/brs_validation/rbrs_variants_per_patient.tsv',
                               sep='\t', index_col=0)['rBRS_71'].reindex(T.Et.index)}

# ============================================================ (5) external cohort accounting
obs = pd.read_csv(f'{ROOT}/results/v3_external/external_cells_obs.tsv.gz', sep='\t')
ded_f = f'{ROOT}/results/v4_external_dedup/external_cells_obs.tsv.gz'
ded = pd.read_csv(ded_f, sep='\t') if os.path.exists(ded_f) else None
DROP = 'GSE148673'

orig_comp = obs.compartment.value_counts()
lost_comp = obs[obs.dataset == DROP].compartment.value_counts()
rows = []
for c in orig_comp.index:
    r = dict(compartment=c, original_cells=int(orig_comp[c]),
             cells_from_GSE148673=int(lost_comp.get(c, 0)),
             pct_from_GSE148673=round(100 * lost_comp.get(c, 0) / orig_comp[c], 1))
    if ded is not None:
        r['deduplicated_cells'] = int((ded.compartment == c).sum())
    rows.append(r)
EXT = pd.DataFrame(rows).sort_values('original_cells', ascending=False)
EXT.to_csv(f'{OUT}/table_external_cell_accounting.tsv', sep='\t', index=False)
print('=== (5) external cohort cell accounting ===')
print('original_cells and pct_from_GSE148673 use the ORIGINAL compartment assignment;')
print('deduplicated_cells comes from the fresh embedding, so the two columns are not a subtraction.')
print(EXT.to_string(index=False))
acc = dict(original_cells=int(len(obs)), excluded_cells=int((obs.dataset == DROP).sum()),
           original_minus_excluded=int(len(obs) - (obs.dataset == DROP).sum()),
           deduplicated_cells=int(len(ded)) if ded is not None else None,
           original_samples=int(obs['sample'].nunique()),
           deduplicated_samples=int(ded['sample'].nunique()) if ded is not None else None,
           original_datasets=int(obs.dataset.nunique()),
           deduplicated_datasets=int(ded.dataset.nunique()) if ded is not None else None)
acc['reconciles'] = acc['original_minus_excluded'] == acc['deduplicated_cells']
print('\n' + json.dumps(acc, indent=1))

# ============================================================ (6)+(7) one scoring path, one population
F = FastScorer(T.Et)
COLS = {k: F.cols(T.sigs[k]) for k in T.states}
sd0 = lambda v: v / (np.nanstd(v) or 1)


def state_score(cols, pop):
    """Signature score restricted to the analysis population, then standardised within it, so that
    'OR per SD' means per SD among the patients actually analysed - the convention used in subtype_attenuation/v4_06."""
    v = pd.Series(F.score(cols), index=F.index).reindex(pop)
    return (v / (v.std() or 1)).rename('x')


def fit_state(y, pop, cols, extra=None):
    x = state_score(cols, pop)
    X = pd.concat([T.COV.reindex(pop), x] + ([extra.reindex(pop)] if extra is not None else []), axis=1)
    return fit_logit(y.reindex(pop), X)


def configuration(endpoint, subtype_name, pop=None, label=None):
    """Base and adjusted models for all 103 states on one population, plus the across-state statistic."""
    score = SUBTYPE[subtype_name]
    if pop is None:
        pop = T.population(endpoint, score.rename('subtype'))
    y = T.nodal[endpoint]
    sc = (score.reindex(pop) / score.reindex(pop).std()).rename('subtype')
    rec = []
    for k in T.states:
        f0, _ = fit_state(y, pop, COLS[k])
        f1, _ = fit_state(y, pop, COLS[k], extra=sc)
        v = F.score(COLS[k])
        rec.append(dict(
            state=k, compartment=T.cmp[k],
            logOR_base=f0.params['x'] if f0 is not None else np.nan,
            se_base=f0.bse['x'] if f0 is not None else np.nan,
            p_base=f0.pvalues['x'] if f0 is not None else np.nan,
            logOR_adj=f1.params['x'] if f1 is not None else np.nan,
            se_adj=f1.bse['x'] if f1 is not None else np.nan,
            p_adj=f1.pvalues['x'] if f1 is not None else np.nan,
            r_state_subtype=stats.spearmanr(pd.Series(v, index=F.index).reindex(pop),
                                            score.reindex(pop), nan_policy='omit')[0]))
    A = pd.DataFrame(rec).set_index('state')
    A['FDR_base'], A['FDR_adj'] = fdr(A.p_base), fdr(A.p_adj)
    big = A.logOR_base.abs() >= MIN_LOGOR
    A['relative_attenuation_pct'] = np.where(big, 100 * (1 - A.logOR_adj / A.logOR_base), np.nan)
    ok = A.logOR_base.notna() & A.r_state_subtype.notna()
    rho = float(stats.spearmanr(A.logOR_base[ok], A.r_state_subtype[ok])[0])
    sig = A[A.FDR_base < 0.05]
    return A, dict(
        label=label or f'{endpoint} | {subtype_name}', endpoint=endpoint, subtype_measure=subtype_name,
        n=len(pop), n_pos=int(T.nodal[endpoint].reindex(pop).sum()),
        across_state_rho=rho, base_significant=int((A.FDR_base < 0.05).sum()),
        adjusted_significant=int((A.FDR_adj < 0.05).sum()),
        median_attenuation_pct=float(sig.relative_attenuation_pct.median()) if len(sig) else np.nan,
        pct_attenuated_over_50=float(100 * (sig.relative_attenuation_pct.dropna() > 50).mean())
        if len(sig) else np.nan)


CONF, TABLES = [], {}
for ep in ['N1', 'N1_strict']:
    for sn in SUBTYPE:
        A, s = configuration(ep, sn)
        TABLES[(ep, sn)] = A
        CONF.append(s)

# (7) rBRS on exactly the published-BRS population: separates construction from inclusion
for ep in ['N1', 'N1_strict']:
    pop_pub = T.population(ep, SUBTYPE['published BRS'].rename('subtype'))
    pop_both = pop_pub.intersection(T.population(ep, SUBTYPE['rBRS'].rename('subtype')))
    A, s = configuration(ep, 'rBRS', pop=pop_both,
                         label=f'{ep} | rBRS on the published-BRS population')
    TABLES[(ep, 'rBRS_pubpop')] = A
    CONF.append(s)
CFG = pd.DataFrame(CONF)
CFG.to_csv(f'{OUT}/table_configurations.tsv', sep='\t', index=False)
print('\n=== (6)+(7) every configuration, one scoring path ===')
print(CFG.round(4).to_string(index=False))

print('\n=== (7) construction versus inclusion, decomposed ===')
dec = []
for ep in ['N1', 'N1_strict']:
    g = CFG[CFG.endpoint == ep].set_index('label')
    pubk, rbrk = f'{ep} | published BRS', f'{ep} | rBRS'
    samek = f'{ep} | rBRS on the published-BRS population'
    dec.append(dict(
        endpoint=ep,
        rho_published=g.loc[pubk, 'across_state_rho'],
        rho_rBRS_same_patients=g.loc[samek, 'across_state_rho'],
        rho_rBRS_full_cohort=g.loc[rbrk, 'across_state_rho'],
        due_to_score_construction=g.loc[samek, 'across_state_rho'] - g.loc[pubk, 'across_state_rho'],
        due_to_patient_inclusion=g.loc[rbrk, 'across_state_rho'] - g.loc[samek, 'across_state_rho'],
        base_sig_published=int(g.loc[pubk, 'base_significant']),
        base_sig_rBRS_same_patients=int(g.loc[samek, 'base_significant']),
        base_sig_rBRS_full_cohort=int(g.loc[rbrk, 'base_significant'])))
DEC = pd.DataFrame(dec)
DEC.to_csv(f'{OUT}/table_construction_vs_inclusion.tsv', sep='\t', index=False)
print(DEC.round(4).to_string(index=False))

# ---------------------------------------------------------------- attenuation definitions
print('\n=== (6) attenuation denominator and bootstrap definition ===')
print(f'relative attenuation = 100 * (1 - adjusted log OR / base log OR); denominator is the BASE log OR,')
print(f'computed only where |base log OR| >= {MIN_LOGOR}, since a ratio of near-zero coefficients is noise.')

A, _ = TABLES[('N1_strict', 'published BRS')], None
pop = T.population('N1_strict', SUBTYPE['published BRS'].rename('subtype'))
y = T.nodal['N1_strict']
score = SUBTYPE['published BRS']
SIG = A.index[A.FDR_base < 0.05].tolist()
KEEP = [k for k in SIG if abs(A.loc[k, 'logOR_base']) >= MIN_LOGOR]
print(f'states significant in the base model: {len(SIG)}; of those, {len(KEEP)} have |base log OR| >= '
      f'{MIN_LOGOR} and so contribute to the median attenuation.')

pos = np.arange(len(pop))
boot = {'filter re-applied per resample': [], 'state set fixed to the reported states': []}
for _ in range(N_BOOT):
    take = pop[rng.choice(pos, len(pos), replace=True)]
    yb = y.reindex(take).reset_index(drop=True)
    cb = T.COV.reindex(take).reset_index(drop=True)
    sb = (score.reindex(take) / score.reindex(take).std()).reset_index(drop=True).rename('subtype')
    va, vb = [], []
    for k in SIG:
        xb = state_score(COLS[k], take).reset_index(drop=True).rename('x')
        f0, _ = fit_logit(yb, pd.concat([cb, xb], axis=1))
        f1, _ = fit_logit(yb, pd.concat([cb, sb, xb], axis=1))
        if f0 is None or f1 is None:
            continue
        val = 100 * (1 - f1.params['x'] / f0.params['x'])
        if abs(f0.params['x']) >= MIN_LOGOR:
            va.append(val)
        if k in KEEP:
            vb.append(val)
    if va:
        boot['filter re-applied per resample'].append(np.median(va))
    if vb:
        boot['state set fixed to the reported states'].append(np.median(vb))
BR = []
for k, v in boot.items():
    v = pd.Series(v).dropna()
    BR.append(dict(bootstrap_definition=k, n_resamples=len(v), mean=float(v.mean()),
                   lo95=float(v.quantile(.025)), hi95=float(v.quantile(.975))))
BOOT = pd.DataFrame(BR)
BOOT.to_csv(f'{OUT}/table_bootstrap_definitions.tsv', sep='\t', index=False)
print(f'\nobserved median attenuation: {A[A.FDR_base < 0.05].relative_attenuation_pct.median():.2f}%')
print(BOOT.round(2).to_string(index=False))

json.dump(dict(external_accounting=acc,
               external_by_compartment=EXT.to_dict('records'),
               configurations=CFG.round(4).to_dict('records'),
               construction_vs_inclusion=DEC.round(4).to_dict('records'),
               attenuation_denominator='base log OR, where |base log OR| >= %.2f' % MIN_LOGOR,
               n_base_significant=len(SIG), n_contributing_to_median=len(KEEP),
               bootstrap_definitions=BOOT.round(2).to_dict('records')),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary written ===')
