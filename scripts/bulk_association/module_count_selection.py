"""Co-variation module count: silhouette and patient-bootstrap stability.

Fig. 6a reports four modules. That four was not selected on any criterion: coordinated_programmes
walks k = 4, 5, 6, 7, 8 and stops at the first value the tree can produce, which is 4, so the number
is an artefact of the loop order. This script supplies a basis for it.

Nothing here touches the subtype axis. The module count must be fixed on the structure of the
state-state correlation matrix alone; selecting k by how well the modules correlate with the
BRAF-RAS score would make the subsequent subtype association circular. The subtype correlations are
computed at the end, after k is fixed, for reporting only.

Everything upstream is identical to coordinated_programmes: the same TCGA population (N1_strict with
a published BRS), the same 103 cellular-state signature scores, the same Spearman state-by-state
correlation across patients, the same 1 - rho distance and the same average-linkage tree.

  1  Silhouette width of the average-linkage partition at each k, on the precomputed distance.
  2  Patient bootstrap, B resamples with replacement. Each resample re-ranks, recomputes the whole
     correlation matrix, rebuilds the tree and re-cuts at k. Two summaries:
       - adjusted Rand index against the reference partition (stability of the whole partition)
       - Hennig clusterwise Jaccard: for each reference module, the largest Jaccard against any
         bootstrap cluster, averaged over resamples. Hennig's reading: >= 0.75 stable, 0.60-0.75 a
         pattern is present, < 0.50 dissolved.
  3  Selection under a rule fixed before the numbers were seen (see RULE below).

Output: results/v5_coordination/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score, adjusted_rand_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, FastScorer

OUT = f'{ROOT}/results/v5_coordination'
os.makedirs(OUT, exist_ok=True)

KS = range(2, 13)
B = 1000
LINKAGE = 'average'

# ---------------------------------------------------------------- the rule, stated before the run
# A k is admissible only if all three hold. Among the admissible k, take the highest silhouette;
# if two are within 0.01 of each other, take the smaller k. None of these touches the subtype axis.
MIN_JACCARD = 0.75        # every reference module must be stable in Hennig's sense
MIN_ARI = 0.70            # the partition as a whole must survive resampling the patients
MIN_MODULE = 3            # a module of one or two states is not a programme
RULE = (f'admissible if min clusterwise Jaccard >= {MIN_JACCARD}, median bootstrap ARI >= {MIN_ARI} '
        f'and smallest module >= {MIN_MODULE} states; among those, highest silhouette, ties '
        f'(within 0.01) to the smaller k')

T = TCGA()
F = FastScorer(T.Et)
pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUB = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(T.Et.index)
POP = T.population('N1_strict', SUB.rename('subtype'))
ann = pd.read_csv(f'{ROOT}/results/v3_states/annotation/state_annotation.tsv', sep='\t',
                  keep_default_na=False).set_index('state')
sid = lambda k: k.split(' ')[0]
GROUP = {k: ('Malignant' if T.cmp[k] == 'Malignant thyrocyte'
             else 'Stromal' if T.cmp[k] in ('Fibroblast', 'Pericyte/SMC')
             else 'Endothelial' if T.cmp[k] == 'Endothelial' else 'Immune') for k in T.states}

S = pd.DataFrame({k: F.score(F.cols(T.sigs[k])) for k in T.states}, index=F.index).reindex(POP)
X = S.values                                   # patients x states, the bootstrap unit is the row
STATES = list(S.columns)
print(f'patients {X.shape[0]} | cellular states {X.shape[1]} | bootstrap {B} | linkage {LINKAGE}')


def spearman_matrix(M):
    """Spearman correlation between columns: rank each column, then Pearson. Ties get average ranks."""
    R = np.apply_along_axis(stats.rankdata, 0, M)
    return np.corrcoef(R, rowvar=False)


def cut(Rm, k):
    """Average-linkage partition of the states at k, from a correlation matrix."""
    D = 1 - Rm
    np.fill_diagonal(D, 0.0)
    D = np.clip((D + D.T) / 2, 0, None)
    Z = hierarchy.linkage(squareform(D, checks=False), method=LINKAGE)
    return hierarchy.fcluster(Z, k, criterion='maxclust'), D


R0 = spearman_matrix(X)
REF = {}
for k in KS:
    lab, D0 = cut(R0, k)
    REF[k] = lab
_, D0 = cut(R0, 2)

# ---------------------------------------------------------------- 1. silhouette
sil = {}
for k in KS:
    lab = REF[k]
    sil[k] = float(silhouette_score(D0, lab, metric='precomputed')) if len(set(lab)) > 1 else np.nan

# ---------------------------------------------------------------- 2. patient bootstrap
rng = np.random.default_rng(SEED)
ari = {k: [] for k in KS}
jac = {k: np.zeros(len(set(REF[k]))) for k in KS}
nb = {k: 0 for k in KS}
# co-assignment counts, for the consensus view below: how often each pair of states lands together
co = {k: np.zeros((len(STATES), len(STATES))) for k in KS}
for b in range(B):
    idx = rng.integers(0, X.shape[0], X.shape[0])
    Rb = spearman_matrix(X[idx])
    if not np.isfinite(Rb).all():
        continue
    for k in KS:
        lb, _ = cut(Rb, k)
        ref = REF[k]
        if len(set(lb)) < 2:
            continue
        ari[k].append(adjusted_rand_score(ref, lb))
        # Hennig: each reference module against its best-matching bootstrap cluster
        for j, m in enumerate(sorted(set(ref))):
            A = ref == m
            best = max(((A & (lb == c)).sum() / max((A | (lb == c)).sum(), 1)) for c in set(lb))
            jac[k][j] += best
        co[k] += (lb[:, None] == lb[None, :])
        nb[k] += 1
    if (b + 1) % 200 == 0:
        print(f'  bootstrap {b + 1}/{B}')

# Hennig's Jaccard asks whether a module survives intact, which is strict: a module can score low
# simply because the bootstrap tree splits in a different order. The consensus matrix asks the softer
# question - how often do two states end up together at all - and PAC, the share of state pairs whose
# co-assignment is neither near 0 nor near 1, is the usual way to read it (Senbabaoglu et al. 2014).
PAC, WITHIN = {}, {}
iu = np.triu_indices(len(STATES), 1)
for k in KS:
    Mk = co[k] / max(nb[k], 1)
    v = Mk[iu]
    PAC[k] = float(((v > 0.10) & (v < 0.90)).mean())
    ref = REF[k]
    same = (ref[:, None] == ref[None, :])[iu]
    WITHIN[k] = float(v[same].mean())

rows = []
for k in KS:
    lab = REF[k]
    sizes = pd.Series(lab).value_counts().sort_index()
    J = jac[k] / max(nb[k], 1)
    rows.append(dict(k=k, silhouette=sil[k], median_ARI=float(np.median(ari[k])),
                     mean_ARI=float(np.mean(ari[k])), PAC=PAC[k], mean_within_consensus=WITHIN[k],
                     min_cluster_jaccard=float(J.min()), mean_cluster_jaccard=float(J.mean()),
                     n_modules_jaccard_ge_075=int((J >= 0.75).sum()),
                     n_modules_dissolved=int((J < 0.50).sum()),
                     smallest_module=int(sizes.min()), largest_module=int(sizes.max()),
                     module_sizes='/'.join(str(s) for s in sizes.values),
                     cluster_jaccards='/'.join(f'{v:.2f}' for v in J)))
K = pd.DataFrame(rows)
K['admissible'] = ((K.min_cluster_jaccard >= MIN_JACCARD) & (K.median_ARI >= MIN_ARI)
                   & (K.smallest_module >= MIN_MODULE))
K.to_csv(f'{OUT}/table_module_count_selection.tsv', sep='\t', index=False)

print('\n=== 1-2. silhouette and patient-bootstrap stability, k = 2..12 ===')
print(K[['k', 'silhouette', 'median_ARI', 'PAC', 'mean_within_consensus', 'min_cluster_jaccard',
         'mean_cluster_jaccard', 'n_modules_dissolved', 'smallest_module', 'module_sizes',
         'admissible']].round(3).to_string(index=False))

# ---------------------------------------------------------------- 3. selection
adm = K[K.admissible]
if len(adm):
    best = adm.silhouette.max()
    chosen = int(adm[adm.silhouette >= best - 0.01].k.min())
else:
    chosen = int(K.loc[K.silhouette.idxmax(), 'k'])
print(f'\n=== 3. selection ===\nrule: {RULE}')
print(f'admissible k: {sorted(adm.k.tolist()) if len(adm) else "none"}')
print(f'chosen k = {chosen}   (incumbent in Fig. 6a: 4)')

# ---------------------------------------------------------------- the chosen partition, described
MOD = pd.Series(REF[chosen], index=STATES, name='module')
sub = SUB.reindex(POP)
rows = []
for m, ks in MOD.groupby(MOD).groups.items():
    ks = list(ks)
    mod_score = S[ks].apply(lambda c: (c - c.mean()) / c.std()).mean(1)
    r = stats.spearmanr(mod_score, sub, nan_policy='omit')     # reporting only, not selection
    comp = pd.Series([GROUP[k] for k in ks]).value_counts()
    Rk = pd.DataFrame(R0, index=STATES, columns=STATES)
    rows.append(dict(module=int(m), n_states=len(ks),
                     malignant=int(comp.get('Malignant', 0)), stromal=int(comp.get('Stromal', 0)),
                     immune=int(comp.get('Immune', 0)), endothelial=int(comp.get('Endothelial', 0)),
                     mean_within_module_r=float(Rk.loc[ks, ks].values[np.triu_indices(len(ks), 1)].mean())
                     if len(ks) > 1 else np.nan,
                     bootstrap_jaccard=float((jac[chosen] / max(nb[chosen], 1))[sorted(set(REF[chosen])).index(m)]),
                     rho_with_subtype=float(r[0]), p=float(r[1]),
                     example_states='; '.join(ann.label.get(sid(k), sid(k)) for k in ks[:4])))
SEL = pd.DataFrame(rows).sort_values('rho_with_subtype')
SEL.to_csv(f'{OUT}/table_selected_modules.tsv', sep='\t', index=False)
MOD.to_frame().assign(compartment=[T.cmp[k] for k in MOD.index],
                      group=[GROUP[k] for k in MOD.index]).to_csv(
    f'{OUT}/table_state_module_assignment_selected.tsv', sep='\t')
print(f'\n=== the k = {chosen} partition (subtype correlations computed after selection) ===')
print(SEL[['module', 'n_states', 'malignant', 'stromal', 'immune', 'endothelial',
           'mean_within_module_r', 'bootstrap_jaccard', 'rho_with_subtype', 'p']]
      .round(3).to_string(index=False))

# ---------------------------------------------------------------- 4. does the linkage decide this?
# Average linkage is inherited from coordinated_programmes. If the answer moved with the linkage rule the selection
# would be an artefact of that choice, so it is checked rather than assumed.
D0c = 1 - R0
np.fill_diagonal(D0c, 0.0)
D0c = np.clip((D0c + D0c.T) / 2, 0, None)
cd = squareform(D0c, checks=False)
LK = []
for meth in ('average', 'complete', 'ward'):
    Zm = hierarchy.linkage(cd, method=meth)
    for k in KS:
        lab = hierarchy.fcluster(Zm, k, criterion='maxclust')
        if len(set(lab)) < 2:
            continue
        LK.append(dict(linkage=meth, k=k,
                       silhouette=float(silhouette_score(D0c, lab, metric='precomputed')),
                       ARI_vs_average=float(adjusted_rand_score(REF[k], lab)),
                       smallest_module=int(pd.Series(lab).value_counts().min()),
                       module_sizes='/'.join(str(s) for s in
                                             pd.Series(lab).value_counts().sort_index().values)))
LKD = pd.DataFrame(LK)
LKD.to_csv(f'{OUT}/table_module_linkage_sensitivity.tsv', sep='\t', index=False)
print('\n=== 4. linkage sensitivity on the full data ===')
print(LKD.pivot(index='k', columns='linkage', values='silhouette').round(3).to_string())
print('\nsmallest module by linkage:')
print(LKD.pivot(index='k', columns='linkage', values='smallest_module').to_string())

# how the chosen partition relates to the published four
old = pd.Series(REF[4], index=STATES)
print(f'\nagreement with the published 4-module partition: ARI {adjusted_rand_score(old, MOD):.3f}')
print(pd.crosstab(old.rename('published k=4'), MOD.rename(f'selected k={chosen}')).to_string())

json.dump(dict(n_patients=int(X.shape[0]), n_states=int(X.shape[1]), bootstrap=B,
               linkage=LINKAGE, rule=RULE, admissible_k=sorted(int(v) for v in adm.k),
               chosen_k=chosen, incumbent_k=4,
               ari_with_published_4=float(adjusted_rand_score(old, MOD)),
               per_k=K.round(4).to_dict('records'),
               selected_modules=SEL.round(4).to_dict('records')),
          open(f'{OUT}/summary_module_selection.json', 'w'), indent=1)
print('\nwritten to results/v5_coordination/')
