"""The final state-to-population mapping, as set by the curator on 26 Dec 2026.

Reads the frozen mapping (freeze_population_mapping), applies the six decisions below and writes the
mapping every later step uses. It runs no test, fits nothing and tunes nothing; the audit, the
freeze and the sensitivity analyses are unchanged and still run.

  Myeloid_5   C1Q+ macrophage     -> Resident macrophage      modal assignment across the 2,700-point
                                                              threshold grid of
                                                              population_assignment_sensitivity and
                                                              the prior; frozen move held at 40%
  Myeloid_7   C1Q+ macrophage     -> Inflammatory macrophage  modal assignment across the grid and
                                                              the prior; frozen move held at 11%
  Myeloid_10  C1Q+ macrophage     -> GPNMB+ TAM               per-patient marker test names GPNMB+
                                                              TAM in 19 of 30 patients and the
                                                              assigned population in none
  Myeloid_21  Resident macrophage -> Monocyte                 per-patient marker test names monocyte
                                                              in 12 of 22 patients and resident
                                                              macrophage in 1; assigned 28 Dec 2026
  Myeloid_26  Inflammatory macrophage                         unchanged; confirmed by the curator
  TNK_25      ILC                                             unchanged; confirmed by the curator

Myeloid_21 was left unaggregated until 28 Dec 2026, so all 87 microenvironmental states now belong
to a population and the population and state layers cover the same cells. Its pooled per-patient
margin is 0.48 for monocyte against 0.42 for resident macrophage.

The assignment does not settle the biology. Within Myeloid_21 the monocyte score anticorrelates with
the GPNMB (-0.63), C1Q (-0.54) and SPP1 (-0.37) scores, 81% of its cells carry a majority of both
the monocyte and the C1Q marker panels, and every pairwise co-occurrence sits at the rate chance
predicts: the state is a monocyte-to-macrophage gradient captured as one cluster. The alternatives
are retained in unresolved_state_conclusion_sensitivity.

POST HOC: the assignment was made after the sensitivity analysis had been run, so its effect was
known at the time - the monocyte nodal association strengthens from FDR 0.047 to 0.034. It is
recorded here, in Supplementary Table S8b and in the Results, and is not independent support for
that association.

Output: results/v5_states/population_mapping_final.tsv (state, population, compartment, aggregated)
        results/v5_states/table_curator_mapping_decisions.tsv
"""
import os, sys, hashlib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_states'

# state -> (population or None, one-line reason). None = retained but not aggregated.
DECISIONS = {
 'Myeloid_5':  ('Resident macrophage',
                'frozen move into C1Q+ macrophage held at 40% of 2,700 parameter settings; '
                'resident macrophage is both the modal grid assignment and the curated prior'),
 'Myeloid_7':  ('Inflammatory macrophage',
                'frozen move into C1Q+ macrophage held at 11% of 2,700 parameter settings; '
                'inflammatory macrophage is both the modal grid assignment and the curated prior'),
 'Myeloid_10': ('GPNMB+ TAM',
                'per-patient marker test names GPNMB+ TAM in 19 of 30 patients and the frozen '
                'C1Q+ macrophage in none; the two programmes are co-expressed in the same cells '
                '(Spearman +0.50), so the state is one population carrying both'),
 'Myeloid_21': ('Monocyte',
                'per-patient marker test names monocyte in 12 of 22 patients, ahead of GPNMB+ TAM '
                'at 6, and the pooled per-patient score separates monocyte (+0.871) from the next '
                'candidate (+0.387) by a wider margin than the test that resolved Myeloid_10; '
                'assigned on 28 Dec 2026 for consistency with that decision. The grid names '
                'resident macrophage at every setting, which wins the per-patient test in 1 of 22 '
                'patients, and the monocyte and macrophage scores anticorrelate within the state '
                '(Spearman -0.63, -0.54, -0.37), so the state spans a monocyte-macrophage '
                'gradient and the assignment places it at the end the per-patient evidence '
                'favours rather than resolving the gradient. This assignment was made after the '
                'conclusion sensitivity analysis had been run and its effect was therefore known: '
                'it moves the monocyte nodal association from FDR 0.047 to 0.034. That is '
                'disclosed in the Results and in Supplementary Table S8b, and the alternative '
                'assignments remain in the sensitivity analysis.'),
 'Myeloid_26': ('Inflammatory macrophage', 'unchanged from the frozen mapping; confirmed'),
 'TNK_25':     ('ILC',
                'unchanged from the frozen mapping; confirmed. Predominantly ILC with a minority '
                'CD3-expressing subset: CD3E is detected in 26.5% of its cells, 19-fold above the '
                '1.4% ambient floor of non-T cells from the same patients, so the CD3 is not '
                'ambient; ILC wins the per-patient marker test in 17 of 18 patients'),
}
UNAGGREGATED = {s: 'Unresolved monocyte-macrophage state'
                for s, (p, _) in DECISIONS.items() if p is None}


def main():
    FR = pd.read_csv(f'{OUT}/population_mapping_frozen.tsv', sep='\t')
    m = dict(zip(FR.state, FR.population))
    comp = dict(zip(FR.state, FR.compartment))
    rows, changed = [], []
    for s, (p, why) in DECISIONS.items():
        assert s in m, s
        rows.append(dict(state=s, frozen_population=m[s],
                         final_population=p if p else UNAGGREGATED[s],
                         aggregated=p is not None,
                         changed=(p or UNAGGREGATED[s]) != m[s], reason=why))
        if (p or UNAGGREGATED[s]) != m[s]:
            changed.append(s)
    T = pd.DataFrame(rows)
    T.to_csv(f'{OUT}/table_curator_mapping_decisions.tsv', sep='\t', index=False)

    out = []
    for s in FR.state:
        if s in DECISIONS:
            p, _ = DECISIONS[s]
            out.append(dict(state=s, population=p if p else UNAGGREGATED[s],
                            compartment=comp[s], aggregated=p is not None))
        else:
            out.append(dict(state=s, population=m[s], compartment=comp[s], aggregated=True))
    F = pd.DataFrame(out).sort_values(['compartment', 'population', 'state'])
    F.to_csv(f'{OUT}/population_mapping_final.tsv', sep='\t', index=False)

    agg = F[F.aggregated]
    sha = hashlib.sha256(
        '\n'.join(f'{r.state}\t{r.population}' for _, r in
                  F.sort_values('state').iterrows()).encode()).hexdigest()[:16]
    print(f'{len(F)} states; {len(agg)} aggregated into {agg.population.nunique()} populations; '
          f'{len(F) - len(agg)} retained but not aggregated')
    print(f'changed from the frozen mapping: {changed}')
    print(f'final mapping sha256[:16] = {sha}')
    print()
    print(T[['state', 'frozen_population', 'final_population', 'aggregated', 'changed']].to_string(index=False))
    print()
    print('populations whose membership changed:')
    old = FR.groupby('population').state.apply(set)
    new = agg.groupby('population').state.apply(set)
    for p in sorted(set(old.index) | set(new.index)):
        a, b = old.get(p, set()), new.get(p, set())
        if a != b:
            print(f'  {p:26s} {len(a)} -> {len(b)} states   '
                  f'out: {sorted(a - b) or "-"}   in: {sorted(b - a) or "-"}')
    pd.Series({'final_mapping_sha256_16': sha, 'n_states': len(F), 'n_aggregated': len(agg),
               'n_populations': int(agg.population.nunique()),
               'n_changed': len(changed)}).to_frame('value').rename_axis('metric') \
        .to_csv(f'{OUT}/table_curator_mapping_summary.tsv', sep='\t')


if __name__ == '__main__':
    main()
