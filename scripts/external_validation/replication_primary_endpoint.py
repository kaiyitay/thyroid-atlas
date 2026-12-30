"""The external replication repeated on the primary-endpoint signature set.

harmonised_replication evaluates the 58 signatures that reached FDR < 0.05 for nodal metastasis in TCGA under the
ALL-COMERS nodal definition - any pN1 against any pN0, n = 414 with 207 pN1. That is the paper's
sensitivity definition, not its primary one. The primary definition requires at least one
documented examined node (N1_strict, n = 360 with 207 pN1) and is what Fig. 4a reports; under it
43 of the 119 signatures reach FDR < 0.05.

This script repeats the replication on those 43, and changes nothing else. Same cohorts, same
loaders, same scoring, same estimands, same bootstrap and permutation procedure, same seed. The
cohort loaders and the TCGA object come from utils.replication_cohorts and utils.tcga_data, the
same modules harmonised_replication uses, so no loading or harmonisation logic is duplicated here
and the two analyses cannot drift apart.

Two things necessarily differ, both consequences of the new selection rule:

  1. The signature set: 43 (36 states + 7 cell-restricted pathways) in place of 58 (47 + 11).
  2. Orientation. A signature's signed shift is its AUROC shift multiplied by the direction of its
     TCGA odds ratio, taken here from the N1_strict run, which is what selects the set. harmonised_replication took
     it from the all-comers run for the same reason. The two directions agree for every one of the
     43, so this choice changes no value; it is made explicit because the alternative would be to
     orient a primary-endpoint set by a sensitivity-endpoint statistic.

This supersedes the 58-signature analysis. On 27 December 2026 the 58 were withdrawn and this
became the replication reported in Supplementary Table S10a. harmonised_replication still runs and its outputs are
kept on disk - it also produces the subtype projection behind Table S10d, Table S10j and Fig. 5e,
which is computed over all 103 states and does not depend on the replication set - but its
`table_harmonised_*` outputs are no longer cited by any table, figure or manuscript number.

Output: results/v5_replication_primary/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------- the same cohorts and setup
# The TCGA object, the two external cohorts, the cohort mapping and the shared covariates, as the
# harmonised replication defines them. Nothing of that analysis is rerun or overwritten here.
from utils.replication_cohorts import load_replication_cohorts
from utils.tcga_data import SEED, score_signature, fit_logit, fdr

_R = load_replication_cohorts()
T, COHORTS, SHARED = _R.T, _R.COHORTS, _R.SHARED
# harmonised_replication calls the all-comers TCGA configuration "original" because it was the endpoint that
# selected its signature set. That set is withdrawn, so the label would now mislead: here both
# TCGA configurations are evaluation cohorts and neither is the selection endpoint except
# N1_strict. Renamed to say what it is.
COHORTS = {('TCGA (N1, all-comers)' if k == 'TCGA (N1, original)' else k): v
           for k, v in COHORTS.items()}
FROZEN58 = list(_R.FROZEN)
rng = np.random.default_rng(SEED)

OUT = f'{ROOT}/results/v5_replication_primary'
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- the primary-endpoint set
A = pd.read_csv(f'{ROOT}/results/v5_association/table_association_two_resolutions.tsv', sep='\t')
PRI = A[(A.tier == 'fine') & (A.endpoint == 'N1_strict')].set_index('signature')
SEL = PRI[PRI.FDR < 0.05]
FROZEN = [s for s in SEL.index if s in T.sigs]
assert len(FROZEN) == len(SEL), 'every primary-endpoint signature must carry a scored gene set'
DIR = SEL.OR.apply(lambda o: 1.0 if o > 1 else -1.0)

ALL = A[(A.tier == 'fine') & (A.endpoint == 'N1')].set_index('signature')
DIR58 = ALL.loc[FROZEN58].OR.apply(lambda o: 1.0 if o > 1 else -1.0)
_shared = [s for s in FROZEN if s in FROZEN58]
assert all(DIR[s] == DIR58[s] for s in _shared), 'orientation differs between the two endpoints'

print(f'primary-endpoint set: {len(FROZEN)} signatures '
      f'({sum(1 for s in FROZEN if T.kind.get(s) == "state")} states + '
      f'{sum(1 for s in FROZEN if T.kind.get(s) != "state")} cell-restricted pathways)')
print(f'  of these, {len(_shared)} are also in the 58 of harmonised_replication; '
      f'{len(set(FROZEN) - set(FROZEN58))} are new and '
      f'{len(set(FROZEN58) - set(FROZEN))} of the 58 are dropped')
print('  orientation identical on every shared signature: yes')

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
                 AUROC=float(roc_auc_score(d.y, d.x)), tcga_direction=float(DIR[s]))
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
print('\n=== harmonised estimands over the primary-endpoint set ===')
print(agg.round(3).to_string(index=False))

# ---------------------------------------------------------------- CI and permutation tests
NPERM = int(os.environ.get('V5_NPERM', '10000'))
perm_rows = []
for cname, (E, y, clin) in COHORTS.items():
    sub = H[H.cohort == cname]
    if not len(sub):
        continue
    SC = pd.DataFrame({s: score_signature(E, T.sigs[s])[0] for s in sub.signature})
    yy = y.reindex(SC.index).dropna()
    SC = SC.reindex(yy.index)
    obs = float(sub.signed_AUROC_shift.mean())
    bs = []
    for _ in range(1000):
        take = yy.index[rng.choice(len(yy), len(yy), replace=True)]
        if yy.loc[take].nunique() < 2:
            continue
        v = [(roc_auc_score(yy.loc[take], SC[s].loc[take]) - 0.5) * DIR[s] for s in sub.signature]
        bs.append(np.mean(v))
    pr = []
    for _ in range(NPERM // 10):
        yp = pd.Series(rng.permutation(yy.values), index=yy.index)
        v = [(roc_auc_score(yp, SC[s]) - 0.5) * DIR[s] for s in sub.signature]
        pr.append(np.mean(v))
    pr = np.array(pr)
    perm_rows.append(dict(cohort=cname, n_signatures=len(sub), observed_mean_shift=obs,
                          boot_lo95=float(np.quantile(bs, .025)),
                          boot_hi95=float(np.quantile(bs, .975)),
                          p_one_sided_same_direction=float((pr >= obs).mean()),
                          p_two_sided=float((np.abs(pr) >= abs(obs)).mean()),
                          n_permutations=len(pr)))
PERM = pd.DataFrame(perm_rows)
PERM.to_csv(f'{OUT}/table_signed_shift_tests.tsv', sep='\t', index=False)
print('\n=== mean signed AUROC shift, with CI and patient-level permutation tests ===')
print(PERM.round(4).to_string(index=False))

# ---------------------------------------------------------------- concordance and strength
conc = H[H.cohort.isin(['GSE60542', 'GSE153659'])].groupby(['cohort', 'compartment']).agg(
    n=('signature', 'size'), frac_same_direction=('same_direction_as_TCGA', 'mean'),
    mean_shift=('signed_AUROC_shift', 'mean')).reset_index()
conc.to_csv(f'{OUT}/table_concordance_by_compartment.tsv', sep='\t', index=False)
print('\n=== concordance by compartment ===')
print(conc.round(3).to_string(index=False))

strength = []
for cname in ['GSE60542', 'GSE153659']:
    sub = H[H.cohort == cname].set_index('signature')
    sr = stats.spearmanr(np.log(PRI.OR.reindex(sub.index).astype(float)).abs(),
                         sub.signed_AUROC_shift, nan_policy='omit')
    strength.append(dict(cohort=cname, n=len(sub),
                         spearman_discovery_strength_vs_shift=float(sr[0]), p=float(sr[1])))
ST = pd.DataFrame(strength)
ST.to_csv(f'{OUT}/table_strength_vs_discrepancy.tsv', sep='\t', index=False)
print('\n=== do the strongest discovery associations show the largest discrepancies? ===')
print(ST.round(4).to_string(index=False))

json.dump(dict(n_primary=len(FROZEN),
               n_states=int(sum(1 for s in FROZEN if T.kind.get(s) == 'state')),
               n_pathways=int(sum(1 for s in FROZEN if T.kind.get(s) != 'state')),
               n_shared_with_58=len(_shared),
               n_new=len(set(FROZEN) - set(FROZEN58)),
               n_dropped_from_58=len(set(FROZEN58) - set(FROZEN)),
               dropped=sorted(set(FROZEN58) - set(FROZEN)),
               added=sorted(set(FROZEN) - set(FROZEN58))),
          open(f'{OUT}/selection.json', 'w'), indent=1)
print(f'\nwrote {OUT}/')
