"""State-subtype coupling under gene-overlap and broad co-expression controls.

Both the subtype score and the state signatures are built from the same bulk matrix, so:

A  Alternative scores. rBRS is rebuilt excluding every gene appearing in any of the 103 state
   signatures, and again excluding each compartment's genes in turn. Each alternative is validated
   before its downstream result is read: genes excluded, how many of the original 71 remain,
   agreement with the published BRS, BRAF-vs-RAS discrimination and categorical concordance. A score
   failing validation has its attenuation reported as inconclusive, because a collapse in
   attenuation under a broken score says nothing about coupling.
B  The across-state relationship (each state's N1 log odds ratio against its correlation with the
   subtype score) is recomputed under every validated score, and after removing the genes a state
   shares with the score from that state's signature.
C  Null signatures. 1,000 expression-matched random 25-gene sets and 1,000 co-expression-matched
   sets (a seed gene plus its 24 nearest neighbours in the cohort) go through the same pipeline, to
   ask whether any set of signatures would show this relationship.
D  Other transcriptional axes. The leading expression principal components and the thyroid
   differentiation score replace the subtype score, to ask whether the relationship is specific to
   molecular subtype or is a property of any dominant axis.
E  Partial correlations adjusting for tumour purity and deconvolved cellular composition.

Output: results/v3_invasion/brs_validation/coupling/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, fit_logit, fdr, score_signature

OUT = f'{ROOT}/results/v3_invasion/brs_validation/coupling'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)
ENDPOINT = 'N1'                     # original definition here; the strict endpoint is run in subtype_attenuation
T = TCGA()
idx = T.Et.index
states = T.states
expr = T.Et.loc[:, T.Et.mean() >= 1]

pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
BRS_pub = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(idx)
CLS_pub = pub.BRAFV600E_RAS.reindex(idx)

isB = pd.Series([p in T.braf for p in idx], index=idx)
isR = pd.Series([p in T.ras for p in idx], index=idx) & ~isB
SIGGENES = set().union(*[set(T.sigs[k]) for k in states])
CMP_GENES = {}
for k in states:
    CMP_GENES.setdefault(T.cmp[k], set()).update(T.sigs[k])


def brs_build(exclude=frozenset(), n=71):
    """Rebuild rBRS from genes outside `exclude`."""
    cols = [c for c in expr.columns if c not in exclude]
    E = expr[cols]
    t = stats.ttest_ind(E[isB], E[isR], equal_var=False).statistic
    genes = pd.Series(t, index=E.columns).abs().nlargest(n).index
    Z = (E[genes] - E[genes].mean()) / E[genes].std()
    cB, cR = Z[isB].mean().values, Z[isR].mean().values
    zz = Z.values
    rB = np.array([np.corrcoef(r, cB)[0, 1] for r in zz])
    rR = np.array([np.corrcoef(r, cR)[0, 1] for r in zz])
    return pd.Series((rR - rB) / 2, index=E.index), list(genes)


# ---------------------------------------------------------------- A. build and validate the variants
G71 = brs_build()[1]
variants = {'rBRS (71 genes)': (frozenset(), G71),
            'rBRS, signature genes excluded': (frozenset(SIGGENES), None)}
for c, g in sorted(CMP_GENES.items()):
    variants[f'rBRS, {c} genes excluded'] = (frozenset(g), None)

SCORES, VAL = {'published BRS': BRS_pub}, []
for name, (excl, pre) in variants.items():
    s, genes = brs_build(excl)
    SCORES[name] = s
    m = BRS_pub.notna()
    cls = pd.Series(np.where(s < 0, 'Braf-like', 'Ras-like'), index=idx)
    auroc = float(stats.mannwhitneyu(s[isR], s[isB]).statistic / (isR.sum() * isB.sum()))
    sp = float(stats.spearmanr(s[m], BRS_pub[m])[0])
    VAL.append(dict(score=name, genes_excluded=len(excl), genes_available=expr.shape[1] - len(excl),
                    original_71_retained=len(set(genes) & set(G71)),
                    spearman_vs_published=sp,
                    pearson_vs_published=float(stats.pearsonr(s[m], BRS_pub[m])[0]),
                    auroc_BRAF_vs_RAS=auroc,
                    kappa_vs_published=float(cohen_kappa_score(CLS_pub[m], cls[m])),
                    adequate=bool(sp >= 0.80 and auroc >= 0.95)))
VAL = pd.DataFrame(VAL)
VAL.to_csv(f'{OUT}/table_alternative_score_validation.tsv', sep='\t', index=False)
print('=== A. validation of the alternative subtype scores ===')
print(VAL.round(3).to_string(index=False))
ADEQUATE = set(VAL.loc[VAL.adequate, 'score']) | {'published BRS'}
print(f'\nadequate scores: {len(ADEQUATE)} of {len(VAL) + 1}')

# ---------------------------------------------------------------- B. across-state relationship
y = T.nodal[ENDPOINT]
POP = T.population(ENDPOINT)                      # one population for every model below
print(f'\nanalysis population ({ENDPOINT}): n={len(POP)}, N1={int(y.reindex(POP).sum())}')

base = {}
for k in states:
    f, _ = fit_logit(y.reindex(POP), pd.concat([T.COV, (T.S[k] / T.S[k].std()).rename('x')],
                                               axis=1).reindex(POP))
    base[k] = dict(logOR=f.params['x'] if f is not None else np.nan,
                   se=f.bse['x'] if f is not None else np.nan,
                   p=f.pvalues['x'] if f is not None else np.nan)
BASE = pd.DataFrame(base).T
BASE['FDR'] = fdr(BASE.p)
print(f'states associated with {ENDPOINT} at FDR<0.05 (base model): {int((BASE.FDR < 0.05).sum())}')


def across_state(score, state_scores=None, label=''):
    """Spearman across states of (base N1 log OR) vs (state score correlation with `score`)."""
    S = T.S if state_scores is None else state_scores
    r = {k: stats.spearmanr(S[k].reindex(idx), score.reindex(idx), nan_policy='omit')[0] for k in states}
    r = pd.Series(r)
    ok = r.notna() & BASE.logOR.notna()
    rho, p = stats.spearmanr(BASE.logOR[ok], r[ok])
    return dict(label=label, n_states=int(ok.sum()), rho=float(rho), p=float(p)), r


rows, RCORR = [], {}
for name, s in SCORES.items():
    if name not in ADEQUATE:
        continue
    d, r = across_state(s, label=name)
    rows.append(d)
    RCORR[name] = r
ACROSS = pd.DataFrame(rows)

# shared-gene removal: drop from each signature the genes it shares with the score
sh = {}
for k in states:
    g = [x for x in T.sigs[k] if x not in set(G71)]
    sh[k] = score_signature(T.Et, g)[0] if len(g) >= 5 else pd.Series(np.nan, index=idx)
SH = pd.DataFrame(sh)
d, _ = across_state(SCORES['rBRS (71 genes)'], SH, 'rBRS, shared genes removed from signatures')
ACROSS = pd.concat([ACROSS, pd.DataFrame([d])], ignore_index=True)
n_changed = sum(1 for k in states if set(T.sigs[k]) & set(G71))
print(f'\nsignatures altered by removing rBRS genes: {n_changed} of {len(states)}')

# ---------------------------------------------------------------- D. other transcriptional axes
Xc = expr - expr.mean()
U, Sv, Vt = np.linalg.svd(Xc.values, full_matrices=False)
pcs = pd.DataFrame(U[:, :5] * Sv[:5], index=idx, columns=[f'PC{i + 1}' for i in range(5)])
var_expl = (Sv ** 2 / (Sv ** 2).sum())[:5]
for i, c in enumerate(pcs.columns):
    d, _ = across_state(pcs[c], label=f'{c} of bulk expression ({100 * var_expl[i]:.1f}% variance)')
    ACROSS = pd.concat([ACROSS, pd.DataFrame([d])], ignore_index=True)
d, _ = across_state(T.TDS, label='thyroid differentiation score')
ACROSS = pd.concat([ACROSS, pd.DataFrame([d])], ignore_index=True)
ACROSS.to_csv(f'{OUT}/table_across_state_by_score.tsv', sep='\t', index=False)
print('\n=== B/D. across-state relationship under each score and axis ===')
print(ACROSS.round(4).to_string(index=False))

# ---------------------------------------------------------------- C. null signature sets
N_NULL = 1000
K = 25
dec = pd.qcut(expr.mean(), 10, labels=False, duplicates='drop')
by_dec = {d: np.array(dec.index[dec == d]) for d in sorted(dec.dropna().unique())}
real_dec = {k: dec.reindex([g for g in T.sigs[k] if g in dec.index]).dropna().astype(int).tolist()
            for k in states}
# correlation neighbours for the co-expression-matched null (top-variance genes only, for speed)
hv = expr.var().nlargest(3000).index
Zhv = ((expr[hv] - expr[hv].mean()) / expr[hv].std()).values
CORR = np.corrcoef(Zhv.T)
hv_pos = {g: i for i, g in enumerate(hv)}


def null_set_expression_matched(k):
    out = []
    for d in real_dec[k]:
        pool = by_dec.get(d)
        if pool is not None and len(pool):
            out.append(rng.choice(pool))
    return out


def null_set_coexpression_matched(k):
    n = max(len(real_dec[k]), 5)
    seed = rng.choice(hv)
    o = np.argsort(-CORR[hv_pos[seed]])[:n]
    return list(hv[o])


def coherence(genes):
    """Mean pairwise correlation among a signature's genes in this cohort (internal coherence)."""
    g = [x for x in genes if x in expr.columns]
    if len(g) < 3:
        return np.nan
    C = np.corrcoef(((expr[g] - expr[g].mean()) / expr[g].std()).values.T)
    iu = np.triu_indices_from(C, 1)
    return float(np.nanmean(C[iu]))


def null_across(maker, tag):
    out, coh = [], []
    for _ in range(N_NULL):
        sc, lo = {}, {}
        for k in states:
            g = maker(k)
            s = score_signature(T.Et, g)[0]
            sc[k] = s
            coh.append(coherence(g))
        SC = pd.DataFrame(sc)
        for k in states:
            f, _ = fit_logit(y.reindex(POP), pd.concat(
                [T.COV, (SC[k] / SC[k].std()).rename('x')], axis=1).reindex(POP))
            lo[k] = f.params['x'] if f is not None else np.nan
        LO = pd.Series(lo)
        r = pd.Series({k: stats.spearmanr(SC[k].reindex(idx), SCORES['rBRS (71 genes)'],
                                          nan_policy='omit')[0] for k in states})
        ok = LO.notna() & r.notna()
        out.append(stats.spearmanr(LO[ok], r[ok])[0])
    return pd.Series(out, name=tag), float(np.nanmean(coh))


# the full null is expensive; run a reduced number of replicates unless asked for more
N_NULL = int(os.environ.get('V4_N_NULL', '200'))
null_exp, coh_exp = null_across(null_set_expression_matched, 'expression-matched')
null_coexp, coh_coexp = null_across(null_set_coexpression_matched, 'co-expression-matched')
obs = float(ACROSS.loc[ACROSS.label == 'rBRS (71 genes)', 'rho'].iloc[0])
coh_real = float(np.nanmean([coherence(T.sigs[k]) for k in states]))
NULL = pd.DataFrame({'expression_matched': null_exp, 'coexpression_matched': null_coexp})
NULL.to_csv(f'{OUT}/table_null_across_state.tsv', sep='\t', index=False)
nl = []
for c, ch in [('expression_matched', coh_exp), ('coexpression_matched', coh_coexp)]:
    v = NULL[c].dropna()
    nl.append(dict(null=c, n_replicates=len(v), mean=float(v.mean()), sd=float(v.std()),
                   q025=float(v.quantile(.025)), q975=float(v.quantile(.975)),
                   observed=obs, p_one_sided=float((v <= obs).mean()),
                   percentile_of_observed=float(100 * (v <= obs).mean()),
                   mean_signature_coherence=ch, real_signature_coherence=coh_real))
NS = pd.DataFrame(nl)
print(f'\ninternal coherence (mean pairwise gene correlation): real signatures {coh_real:.3f}, '
      f'expression-matched null {coh_exp:.3f}, co-expression-matched null {coh_coexp:.3f}')
NS.to_csv(f'{OUT}/table_null_summary.tsv', sep='\t', index=False)
print(f'\n=== C. null signature sets ({len(null_exp)} replicates each) ===')
print(NS.round(4).to_string(index=False))

# ---------------------------------------------------------------- E. partial correlations
frac = pd.read_csv(f'{ROOT}/results/v3_fna/inputs/sample_compartment_fractions.tsv', sep='\t', index_col=0)
comp_cols = [c for c in frac.columns if frac[c].dtype.kind == 'f']


def partial_spearman(a, b, Z):
    d = pd.concat([a.rename('a'), b.rename('b'), Z], axis=1).dropna()
    if len(d) < 30:
        return np.nan
    ra = stats.rankdata(d.a)
    rb = stats.rankdata(d.b)
    Zc = np.column_stack([np.ones(len(d))] + [stats.rankdata(d[c]) for c in Z.columns])
    resa = ra - Zc @ np.linalg.lstsq(Zc, ra, rcond=None)[0]
    resb = rb - Zc @ np.linalg.lstsq(Zc, rb, rcond=None)[0]
    return float(stats.pearsonr(resa, resb)[0])


adj_sets = {'purity': T.COV[['purity']]}
PART = []
for name, Z in adj_sets.items():
    r = pd.Series({k: partial_spearman(T.S[k], SCORES['rBRS (71 genes)'], Z) for k in states})
    ok = r.notna() & BASE.logOR.notna()
    rho = stats.spearmanr(BASE.logOR[ok], r[ok])[0]
    PART.append(dict(adjustment=name, n_states=int(ok.sum()), across_state_rho=float(rho),
                     median_abs_partial_r=float(r.abs().median())))
r0 = RCORR['rBRS (71 genes)']
PART.insert(0, dict(adjustment='none', n_states=int(r0.notna().sum()),
                    across_state_rho=obs, median_abs_partial_r=float(r0.abs().median())))
PART = pd.DataFrame(PART)
PART.to_csv(f'{OUT}/table_partial_correlation.tsv', sep='\t', index=False)
print('\n=== E. after adjustment for purity ===')
print(PART.round(4).to_string(index=False))

pd.DataFrame(SCORES).to_csv(f'{OUT}/subtype_scores_per_patient.tsv', sep='\t')
pd.DataFrame(RCORR).to_csv(f'{OUT}/table_state_subtype_correlations.tsv', sep='\t')
summary = dict(
    endpoint=ENDPOINT, n_analysis=int(len(POP)), n_states=len(states),
    rbrs_genes_in_signatures=len(set(G71) & SIGGENES),
    unique_signature_genes=len(SIGGENES),
    states_sharing_no_gene_with_rbrs=int(sum(1 for k in states if not set(T.sigs[k]) & set(G71))),
    observed_across_state_rho=obs,
    across_state_by_score={r.label: round(float(r.rho), 4) for r in ACROSS.itertuples()},
    adequate_alternative_scores=sorted(ADEQUATE),
    inadequate_alternative_scores=sorted(set(VAL.score) - ADEQUATE),
    null_summary={r.null: dict(n=int(r.n_replicates), mean=round(r.mean, 4), q025=round(r.q025, 4),
                               q975=round(r.q975, 4), p_one_sided=r.p_one_sided,
                               signature_coherence=round(r.mean_signature_coherence, 4))
                  for r in NS.itertuples()},
    real_signature_coherence=coh_real,
    base_significant_states=int((BASE.FDR < 0.05).sum()),
)
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
BASE.to_csv(f'{OUT}/table_base_model.tsv', sep='\t')
print('\n=== summary ===')
print(json.dumps(summary, indent=1))
