"""Detectable effect size in the replication cohorts, and the matched null under the primary analysis.

(A) Replication power. GSE153659 (24 tumours, 7 N1) and GSE60542 (28 tumours, 17 N1) are small, so
    "did not replicate" means little without the effect size those cohorts could have detected.
    Nodal labels are simulated at a range of true per-signature AUROC shifts while the real score
    matrices are kept, so the correlation between signatures is preserved, and the cohort-level test
    is rerun on each simulation.

(B) The matched null for the across-state correlation, recomputed under the PRIMARY configuration
    (stricter nodal endpoint, published BRS). The null in brs_state_coupling was computed under the
    original configuration, where the observed value was -0.94. The primary observed value is
    weaker, so the null is recomputed on the same footing before the two are compared.

Output: results/v4_power/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, fit_logit, score_signature, FastScorer
from utils.replication_cohorts import load_replication_cohorts

OUT = f'{ROOT}/results/v4_power'
os.makedirs(OUT, exist_ok=True)
N_SIM = int(os.environ.get('V4_N_SIM', '500'))
N_NULL = int(os.environ.get('V4_N_NULL', '300'))
rng = np.random.default_rng(SEED)
T = TCGA()

REP = pd.read_csv(f'{ROOT}/results/v3_invasion/replication/table_replication_per_signature.tsv', sep='\t')
FROZEN = [s for s in REP.loc[REP['TCGA_FDR_N1'] < 0.05, 'signature'] if s in T.sigs]
DIRN = REP.set_index('signature').TCGA_OR_N1.reindex(FROZEN).apply(lambda o: 1.0 if o > 1 else -1.0)

# ---------------------------------------------------------------------------- (A) replication power
# The replication set is the 43 signatures significant under the PRIMARY nodal endpoint
# (replication_primary_endpoint.py). Until 27 December 2026 this read the 58 selected under
# the all-comers endpoint; that set was withdrawn, so the power analysis follows the set it bounds.
H = pd.read_csv(f'{ROOT}/results/v5_replication_primary/table_harmonised_per_signature.tsv', sep='\t')
TCGA_SHIFT = float(H[H.cohort == 'TCGA (N1_strict)'].signed_AUROC_shift.mean())
print(f'TCGA mean signed AUROC shift over the replication set: {TCGA_SHIFT:+.4f}')
print('This is the effect the replication cohorts needed to detect.\n')


_COH = {}


def cohort_scores(name):
    """Real signature score matrix and outcome for a replication cohort."""
    if name in _COH:
        return _COH[name]
    R_ = load_replication_cohorts()
    E, y = (R_.E60, R_.y60) if name == 'GSE60542' else (R_.E153, R_.y153)
    SC = pd.DataFrame({s: score_signature(E, T.sigs[s])[0] for s in FROZEN})
    SC = SC.apply(lambda c: (c - c.mean()) / c.std())
    _COH[name] = (SC, y.reindex(SC.index))
    return _COH[name]


def mean_shift(y, SC):
    return float(np.mean([(roc_auc_score(y, SC[s]) - 0.5) * DIRN[s] for s in SC.columns]))


def power_curve(name, shifts=(0.00, 0.05, 0.08, 0.10, 0.13, 0.15, 0.20, 0.25)):
    SC, y = cohort_scores(name)
    n, npos = len(y), int(y.sum())
    # a common latent factor reproduces the observed correlation between signature scores
    load = np.array([DIRN[s] for s in SC.columns])
    latent = (SC.values * load).mean(1)
    latent = (latent - latent.mean()) / latent.std()
    # null distribution of the cohort statistic, by permuting the outcome
    null = []
    for _ in range(N_SIM):
        yp = pd.Series(rng.permutation(y.values), index=y.index)
        null.append(mean_shift(yp, SC))
    crit = float(np.quantile(null, 0.95))          # one-sided 5% critical value
    rows = []
    for d in shifts:
        # choose nodal status so that a tumour's probability rises with the latent factor;
        # beta is set so the induced per-signature AUROC shift is about d
        beta = d * 6.5
        p = 1 / (1 + np.exp(-(beta * latent + np.log(npos / max(n - npos, 1)))))
        hits, obs = 0, []
        for _ in range(N_SIM):
            ys = pd.Series((rng.random(n) < p).astype(float), index=y.index)
            if ys.nunique() < 2:
                continue
            m = mean_shift(ys, SC)
            obs.append(m)
            hits += (m > crit)
        rows.append(dict(cohort=name, n=n, n_pos=npos, target_shift=d,
                         realised_mean_shift=float(np.mean(obs)),
                         power_one_sided_5pct=hits / max(len(obs), 1),
                         critical_value=crit))
    return pd.DataFrame(rows)


POW = pd.concat([power_curve('GSE60542'), power_curve('GSE153659')], ignore_index=True)
POW.to_csv(f'{OUT}/table_replication_power.tsv', sep='\t', index=False)
print('=== power of the cohort-level replication test (one-sided, 5%) ===')
print('target_shift is the true per-signature AUROC shift that was simulated.')
print(POW.round(4).to_string(index=False))

det = []
for c, g in POW.groupby('cohort'):
    ok = g[g.power_one_sided_5pct >= 0.80]
    at_tcga = g.iloc[(g.target_shift - abs(TCGA_SHIFT)).abs().argsort()[:1]]
    det.append(dict(cohort=c, n=int(g.n.iloc[0]), n_pos=int(g.n_pos.iloc[0]),
                    power_at_TCGA_effect=float(at_tcga.power_one_sided_5pct.iloc[0]),
                    min_shift_with_80pct_power=float(ok.target_shift.min()) if len(ok) else np.nan))
DET = pd.DataFrame(det)
DET.to_csv(f'{OUT}/table_detectable_effects.tsv', sep='\t', index=False)
print('\n=== what each cohort could actually detect ===')
print(DET.round(3).to_string(index=False))

# ---------------------------------------------------------------- (B) matched null, primary setting
pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
score = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(T.Et.index)
ENDPOINT = 'N1_strict'
y = T.nodal[ENDPOINT]
POP = T.population(ENDPOINT, score.rename('subtype'))
yy, cov = y.reindex(POP), T.COV.reindex(POP)
expr = T.Et.loc[POP]
sd = lambda s: s / s.std()
print(f'\n=== (B) matched nulls under the primary configuration ({ENDPOINT}, published BRS, n={len(POP)}) ===')


# FastScorer pre-standardises the gene matrix once; it is numerically identical to score_signature
# (verified to zero difference across all 103 states), so the nulls and the observed value come from one
# scoring path.
F = FastScorer(expr)
GENES = F.genes
SUBT = score.reindex(POP).values


def across_from(cols_by_state):
    """Across-state correlation: per state, the nodal log OR and the state-subtype correlation."""
    lo, rr = [], []
    for cols in cols_by_state:
        v = F.score(cols)
        s = v / (v.std(ddof=0) or 1)
        f, _ = fit_logit(yy, pd.concat([cov, pd.Series(s, index=POP, name='x')], axis=1))
        lo.append(f.params['x'] if f is not None else np.nan)
        rr.append(stats.spearmanr(v, SUBT, nan_policy='omit')[0])
    lo, rr = np.array(lo), np.array(rr)
    ok = ~np.isnan(lo) & ~np.isnan(rr)
    return float(stats.spearmanr(lo[ok], rr[ok])[0])


coherence = F.coherence
REAL = [F.cols(T.sigs[k]) for k in T.states]
OBS = across_from(REAL)
real_coh = float(np.nanmean([coherence(c) for c in REAL]))
print(f'observed: {OBS:.4f}   (real signature coherence {real_coh:.3f})')

order = np.argsort(expr.mean().values)            # gene columns, ascending mean expression
rank = np.empty(len(GENES), int)
rank[order] = np.arange(len(GENES))


def draw_expression_matched(_):
    """Random genes matched to each real signature's mean-expression profile."""
    out = []
    for cols in REAL:
        r = rank[cols]
        lo_ = np.maximum(0, r - 250)
        hi_ = np.minimum(len(GENES) - 1, r + 250)
        out.append(order[rng.integers(lo_, hi_ + 1)].tolist())
    return out


def draw_coexpression_matched(_):
    """A random seed gene plus its strongest correlates, matching co-expression structure."""
    out = []
    for cols in REAL:
        sz = max(len(cols), 2)
        j = int(rng.integers(len(GENES)))
        c = F.corr_with_gene(j)
        c[j] = -np.inf
        out.append([j] + np.argpartition(-c, sz - 1)[:sz - 1].tolist())
    return out


nulls = {}
for label, draw in [('expression_matched', draw_expression_matched),
                    ('coexpression_matched', draw_coexpression_matched)]:
    vals, cohs = [], []
    for i in range(N_NULL):
        sets = draw(i)
        vals.append(across_from(sets))
        if i < 30:
            cohs.append(np.nanmean([coherence(c) for c in sets]))
        if (i + 1) % 25 == 0:
            print(f'  {label}: {i + 1}/{N_NULL}', flush=True)
    v = pd.Series(vals).dropna()
    nulls[label] = dict(n_replicates=len(v), mean=float(v.mean()), sd=float(v.std()),
                        q025=float(v.quantile(.025)), q975=float(v.quantile(.975)),
                        observed=OBS, percentile_of_observed=float(100 * (v <= OBS).mean()),
                        mean_signature_coherence=float(np.nanmean(cohs)),
                        real_signature_coherence=real_coh)
    pd.Series(vals).to_csv(f'{OUT}/null_{label}_primary.tsv', sep='\t', index=False, header=['rho'])
NUL = pd.DataFrame(nulls).T.reset_index().rename(columns={'index': 'null'})
NUL.to_csv(f'{OUT}/table_null_primary.tsv', sep='\t', index=False)
print(NUL.round(4).to_string(index=False))
print(f'\nreal signature coherence {real_coh:.3f}')

json.dump(dict(tcga_mean_signed_shift=TCGA_SHIFT,
               power=POW.round(4).to_dict('records'),
               detectable=DET.round(3).to_dict('records'),
               primary_observed_across_state_rho=OBS,
               primary_nulls=nulls),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary written ===')
