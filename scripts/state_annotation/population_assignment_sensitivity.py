"""Stability of the population assignment under its own parameters.

The frozen mapping is the fixed point of the audit at one setting of five thresholds. Two of those
thresholds were chosen after seeing what they did, so what is reported is not the setting but the
stability: for each state, how often it lands in each population as the thresholds vary over their
defensible range. Nothing here selects a setting or changes the frozen mapping.

A. Leave-one-out verification. For every state and candidate population the audit's profile test
   must compare the state against a centroid that does not contain it. Both quantities are
   recomputed - r to the leave-one-out centroid and r to the centroid including the state - and the
   inflation leakage would have produced is reported. A state in a population of two is half of its
   own centroid, so the inflation is large there.

B. Patient-level stability. Both resamplings are tabulated for every state - the gene bootstrap and
   the leave-one-patient-out jackknife of the same ordering - and the states where they disagree are
   reported.

C. The parameter grid, a full factorial over:
     HARD_MIN            0.25 0.35 0.50 0.65 0.80   lineage exclusion: share of cells carrying the
                                                    contradictory gene that bars a population
     SUPPORT_MIN         0.80 0.90 0.95 0.99        resampling support a profile preference needs
     SUPPORT_KIND        gene patient both          which resampling has to clear it
     N_HVG               500 1000 2000 4000 8000    variable genes the profile is computed over
     MARKER_MARGIN_MIN   0.00 0.25 0.50             marker-score margin a challenger must clear
     PROFILE_MARGIN_MIN  0.000 0.010 0.050          profile-r margin a challenger must clear
   At every point the audit is iterated to its own fixed point from the curated prior, as
   freeze_population_mapping does, and the mapping recorded. DETECT_MIN is not an axis: it decides
   only whether a verdict carries the "(weak detection)" suffix and can never change a population,
   which is asserted rather than assumed.

   Grid runs use N_BOOT = 400 rather than 1000. That is Monte-Carlo resolution, not a scientific
   threshold: at 400 the support estimate carries a standard error of about 0.02, well inside the
   0.80-0.99 span the grid covers.

Output: results/v5_states/table_centroid_leakage_check.tsv
        results/v5_states/table_profile_support_gene_vs_patient.tsv
        results/v5_states/table_annotation_stability.tsv
        results/v5_states/table_annotation_grid.tsv
"""
import os, sys, itertools, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from state_annotation import population_assignment_audit as V
from state_annotation.population_layer import POP_PRIOR, P2C_PRIOR, published_mapping

# What a state that the published mapping retains but does not aggregate is called in the output.
UNAGGREGATED_LABEL = 'not aggregated into a named population'
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_states'
MAX_PASS = 10
GRID_BOOT = 400

GRID = dict(
    hard_min=[0.25, 0.35, 0.50, 0.65, 0.80],
    support_min=[0.80, 0.90, 0.95, 0.99],
    support_kind=['gene', 'patient', 'both'],
    n_hvg=[500, 1000, 2000, 4000, 8000],
    marker_margin_min=[0.0, 0.25, 0.50],
    profile_margin_min=[0.0, 0.01, 0.05],
)

PRIOR = {s: p for c in POP_PRIOR.values() for p, ss in c.items() for s in ss}
P2C = dict(P2C_PRIOR)
C2P = {c: list(v) for c, v in POP_PRIOR.items()}


# ---------------------------------------------------------------- A. leave-one-out verification
def leakage_check(panel):
    """Recompute the profile correlations with and without the state in its own centroid."""
    G = pd.read_csv(f'{OUT}/pseudobulk_groups_tme.tsv', sep='\t')
    SUM = np.load(f'{OUT}/pseudobulk_sum_tme.npy')
    st = G.group.str.split('|').str[1].values
    nc = G.n_cells.values
    # This check asks whether the audit used leave-one-out centroids, so it has to recompute the
    # correlations under the mapping the audit itself used - which is recorded in its own evidence
    # file.  Reading the mapping from anywhere else makes the check compare two different
    # groupings and fail for every myeloid state, as it does if the published (post-review)
    # mapping is substituted here.  The grid in main() is the part that must track the published
    # mapping, and does.
    EV = pd.read_csv(f'{OUT}/table_population_assignment_evidence.tsv', sep='\t')
    S2P = dict(zip(EV.state, EV.assigned_population))
    states = list(S2P)
    M = pd.DataFrame(
        [np.log1p(SUM[st == s].sum(0) / max(nc[st == s].sum(), 1)) for s in states], index=states)
    rows = []
    for comp in C2P:
        ss = [s for s in states if P2C[S2P[s]] == comp]
        if not ss:
            continue
        pops = [p for p in C2P[comp] if any(S2P[q] == p for q in ss)]
        hv = M.loc[ss].var().nlargest(V.N_HVG).index
        sub = M.loc[ss, hv]
        for s in ss:
            a = S2P[s]
            members = [q for q in ss if S2P[q] == a]
            loo = [q for q in members if q != s]
            v = sub.loc[s].values
            r_in = float(np.corrcoef(v, sub.loc[members].mean().values)[0, 1])
            r_loo = float(np.corrcoef(v, sub.loc[loo].mean().values)[0, 1]) if loo else np.nan
            rows.append(dict(state=s, compartment=comp, assigned_population=a,
                             states_in_population=len(members),
                             r_leave_one_out=round(r_loo, 4) if r_loo == r_loo else np.nan,
                             r_if_state_included=round(r_in, 4),
                             inflation_if_leaked=round(r_in - r_loo, 4) if r_loo == r_loo else np.nan,
                             leave_one_out_defined=bool(loo)))
    T = pd.DataFrame(rows)
    # the audit's own numbers must be the leave-one-out ones
    E = pd.read_csv(f'{OUT}/table_population_assignment_evidence.tsv', sep='\t').set_index('state')
    chk = T.set_index('state')
    ok, bad = 0, []
    for s in chk.index:
        a = E.loc[s, 'profile_r_assigned']
        if a != a:
            continue
        if abs(a - chk.loc[s, 'r_leave_one_out']) < 5e-4:
            ok += 1
        else:
            bad.append((s, a, chk.loc[s, 'r_leave_one_out']))
    assert not bad, f'the audit did not use the leave-one-out centroid for {bad}'
    print(f'A. leave-one-out verified for all {ok} states with a defined centroid; '
          f'{int((~T.leave_one_out_defined).sum())} states sit alone in their population, where the '
          f'profile test is undefined and the audit reports no profile r')
    print(f'   median inflation leakage would have produced: '
          f'{T.inflation_if_leaked.median():.4f}; largest '
          f'{T.inflation_if_leaked.max():.4f} ({T.state[T.inflation_if_leaked.idxmax()]})')
    return T


# ---------------------------------------------------------------- B. gene vs patient support
def support_table():
    E = pd.read_csv(f'{OUT}/table_population_assignment_evidence.tsv', sep='\t')
    T = E[['state', 'compartment', 'assigned_population', 'verdict', 'profile_best_population',
           'profile_r_assigned', 'profile_r_best', 'profile_margin',
           'profile_support', 'profile_support_patient']].copy()
    T['both_defined'] = T.profile_support.notna() & T.profile_support_patient.notna()
    T['agree_at_0.95'] = np.where(T.both_defined,
                                  (T.profile_support >= 0.95) == (T.profile_support_patient >= 0.95),
                                  np.nan)
    d = T[T.both_defined]
    print(f'B. profile preference away from the assigned population in {len(d)} states; '
          f'gene bootstrap and patient jackknife agree at 0.95 in '
          f'{int(d["agree_at_0.95"].sum())} of {len(d)}')
    if len(d):
        print(f'   Spearman between the two supports: '
              f'{d.profile_support.corr(d.profile_support_patient, method="spearman"):.3f}')
    return T


# ---------------------------------------------------------------- C. the grid
def fixed_point(panel, cache, **kw):
    """Iterate the audit to its fixed point from the curated prior, as freeze_population_mapping does."""
    mapping = dict(PRIOR)
    for p_ in range(1, MAX_PASS + 1):
        key = (kw['n_hvg'], tuple(sorted(mapping.items())))
        if key not in cache:
            cache[key] = V.profile_corr(mapping, P2C, C2P, n_hvg=kw['n_hvg'], n_boot=GRID_BOOT)
        E = V.audit(mapping=mapping, panel=panel, prof=cache[key], **kw).set_index('state')
        mv = E.index[E.verdict == 'REASSIGN'].tolist()
        if not mv:
            return mapping, p_, E, True
        for s in mv:
            to = E.loc[s, 'marker_best_population']
            if P2C[to] != P2C[mapping[s]]:
                return mapping, p_, E, False
            mapping[s] = to
    return mapping, MAX_PASS, E, False


def main():
    panel = V.load_panel()
    LK = leakage_check(panel)
    LK.to_csv(f'{OUT}/table_centroid_leakage_check.tsv', sep='\t', index=False)
    SUP = support_table()
    SUP.to_csv(f'{OUT}/table_profile_support_gene_vs_patient.tsv', sep='\t', index=False)

    # The mapping the published results use, resolved exactly as population_layer resolves it.  Reading
    # population_mapping_frozen.tsv by name made this analysis compare the grid against a mapping
    # the curator pass (curated_population_mapping) had superseded at three myeloid states.
    FINAL = published_mapping()
    FROZEN = {s: FINAL.get(s, UNAGGREGATED_LABEL) for s in PRIOR}

    # DETECT_MIN cannot change a population: assert it rather than assume it
    cache = {}
    base = dict(hard_min=V.HARD_MIN, support_min=V.SUPPORT_MIN, support_kind=V.SUPPORT_KIND,
                n_hvg=V.N_HVG, marker_margin_min=0.0, profile_margin_min=0.0)
    m0, _, _, _ = fixed_point(panel, cache, **base)
    for dm in (0.0, 0.1, 0.25, 0.4, 0.6):
        key = (base['n_hvg'], tuple(sorted(m0.items())))
        E = V.audit(mapping=m0, panel=panel, prof=cache[key], detect_min=dm, **base)
        assert (E.verdict == 'REASSIGN').sum() == 0, 'DETECT_MIN changed a reassignment'
    print('C. DETECT_MIN verified inert for the assignment at 0.0, 0.1, 0.25, 0.4 and 0.6')

    keys = list(GRID)
    pts = list(itertools.product(*[GRID[k] for k in keys]))
    print(f'   grid: {len(pts)} points over {", ".join(keys)}', flush=True)
    rows, assign = [], {s: [] for s in PRIOR}
    for i, vals in enumerate(pts):
        kw = dict(zip(keys, vals))
        mapping, npass, E, settled = fixed_point(panel, cache, **kw)
        diff = {s: (FROZEN[s], mapping[s]) for s in mapping if mapping[s] != FROZEN[s]}
        for s in mapping:
            assign[s].append(mapping[s])
        rows.append(dict(**kw, settled=settled, passes=npass,
                         n_moved_from_prior=sum(mapping[s] != PRIOR[s] for s in mapping),
                         n_differs_from_frozen=len(diff),
                         differs_from_frozen='; '.join(f'{s}: {a} -> {b}' for s, (a, b) in diff.items()),
                         n_unresolved=int(E.verdict.str.startswith('UNRESOLVED').sum())))
        if (i + 1) % 100 == 0:
            print(f'   {i + 1}/{len(pts)} points, {len(cache)} distinct profile computations',
                  flush=True)
    GR = pd.DataFrame(rows)
    GR.to_csv(f'{OUT}/table_annotation_grid.tsv', sep='\t', index=False)

    st = []
    for s, got in assign.items():
        vc = pd.Series(got).value_counts()
        st.append(dict(state=s, compartment=P2C[PRIOR[s]], prior_population=PRIOR[s],
                       frozen_population=FROZEN[s], grid_points=len(got),
                       modal_population=vc.index[0], modal_share=round(vc.iloc[0] / len(got), 3),
                       frozen_share=round(vc.get(FROZEN[s], 0) / len(got), 3),
                       n_populations_seen=len(vc),
                       distribution='; '.join(f'{k} {v / len(got):.0%}' for k, v in vc.items()),
                       stable=len(vc) == 1,
                       modal_equals_frozen=vc.index[0] == FROZEN[s]))
    ST = pd.DataFrame(st).sort_values(['frozen_share', 'state'])
    ST.to_csv(f'{OUT}/table_annotation_stability.tsv', sep='\t', index=False)

    print(f'\n   {int(ST.stable.sum())} of {len(ST)} states take the same population at every one of '
          f'{len(pts)} grid points')
    print(f'   {int((ST.frozen_share == 1).sum())} hold the frozen population everywhere; '
          f'{int((~ST.modal_equals_frozen).sum())} have a modal population other than the frozen one')
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(ST[~ST.stable][['state', 'prior_population', 'frozen_population', 'modal_population',
                              'frozen_share', 'n_populations_seen', 'distribution']]
              .to_string(index=False))
        print('\n   grid points by number of states differing from the frozen mapping:')
        print(GR.n_differs_from_frozen.value_counts().sort_index().to_string())
        print('\n   most frequent differences:')
        d = GR.differs_from_frozen[GR.differs_from_frozen != ''].value_counts()
        print(d.head(15).to_string())


if __name__ == '__main__':
    main()
