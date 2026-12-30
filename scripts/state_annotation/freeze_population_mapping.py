"""Apply the assignment audit and freeze the population mapping.

population_assignment_audit writes evidence; this applies it. The only verdict that moves a state is
REASSIGN, given when the marker test and the bootstrapped profile test name the same alternative.
UNRESOLVED states are never moved: they are listed and carried in the manuscript as stated
ambiguities. Nothing here reads a clinical endpoint, an abundance test or any TCGA result.

Moving a state changes the centroid of the population it leaves and the one it joins, so the audit
is rerun after every pass and the freeze is the fixed point: the mapping at which a fresh audit
proposes no further move. The loop is deterministic and bounded; if it has not settled in MAX_PASS
passes it stops and says so rather than picking one of the states it is cycling between.

Output: results/v5_states/population_mapping_frozen.tsv   the mapping every later script reads
        results/v5_states/table_population_freeze_log.tsv the decision and evidence for all 87
"""
import os, sys, subprocess, hashlib, datetime
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from state_annotation.population_layer import POP_PRIOR, P2C_PRIOR, FROZEN

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f'{ROOT}/results/v5_states'
EV = f'{OUT}/table_population_assignment_evidence.tsv'
EV0 = f'{OUT}/table_population_assignment_evidence_prior.tsv'
MAX_PASS = 10


def audit():
    subprocess.run([sys.executable, f'{HERE}/v5_25_population_audit.py'],
                   check=True, capture_output=True)
    return pd.read_csv(EV, sep='\t').set_index('state')


def write(mapping):
    pd.DataFrame([dict(state=s, population=p, compartment=P2C_PRIOR[p])
                  for s, p in mapping.items()]).sort_values(['compartment', 'population', 'state']) \
      .to_csv(FROZEN, sep='\t', index=False)


def main():
    prior = {s: p for c in POP_PRIOR.values() for p, ss in c.items() for s in ss}
    if os.path.exists(FROZEN):
        os.remove(FROZEN)                       # always start the loop from the curated prior
    E = audit()
    E.to_csv(EV0, sep='\t')                     # the audit of the prior, kept as the record
    mapping, trail = dict(prior), []

    for p_ in range(1, MAX_PASS + 1):
        mv = E.index[E.verdict == 'REASSIGN'].tolist()
        if not mv:
            break
        for s in mv:
            to = E.loc[s, 'marker_best_population']
            assert P2C_PRIOR[to] == P2C_PRIOR[mapping[s]], f'{s} would cross a compartment'
            trail.append((p_, s, mapping[s], to, float(E.loc[s, 'profile_support'])))
            mapping[s] = to
        write(mapping)
        E = audit()
    else:
        sys.exit(f'did not settle in {MAX_PASS} passes; still proposing '
                 f'{E.index[E.verdict == "REASSIGN"].tolist()}')

    write(mapping)
    rows = []
    for s, p1 in mapping.items():
        r = E.loc[s]
        rows.append(dict(
            state=s, population=p1, compartment=P2C_PRIOR[p1],
            prior_population=prior[s], changed=p1 != prior[s],
            verdict_at_fixed_point=r.verdict,
            marker_best=r.marker_best_population,
            marker_score_assigned=r.marker_score_assigned, marker_score_best=r.marker_score_best,
            max_detect=r.max_detect_assigned,
            profile_best=r.profile_best_population,
            profile_r_assigned=r.profile_r_assigned, profile_r_best=r.profile_r_best,
            profile_support=r.profile_support,
            hard_exclusions_fired=r.barred_by_hard_exclusion,
            positive_markers=r.positive_markers, population_kind=r.population_kind,
            reference=r.reference))
    T = pd.DataFrame(rows).sort_values(['compartment', 'population', 'state'])
    h = hashlib.sha256(open(FROZEN, 'rb').read()).hexdigest()[:16]
    T.assign(frozen_on=datetime.date.today().isoformat(), mapping_sha256_16=h,
             passes_to_fixed_point=p_ - 1).to_csv(f'{OUT}/table_population_freeze_log.tsv',
                                                  sep='\t', index=False)

    print(f'fixed point after {p_ - 1} pass(es); {int(T.changed.sum())} of {len(T)} states moved; '
          f'sha256[:16] {h}')
    for q, s, a, b, sup in trail:
        print(f'  pass {q}: {s:12s} {a}  ->  {b}   (profile support {sup:.2f})')
    print('\nleft for a human (not moved):')
    u = T[T.verdict_at_fixed_point.str.startswith('UNRESOLVED')]
    print(u[['state', 'population', 'marker_best', 'profile_best']].to_string(index=False)
          if len(u) else '  none')
    empty = {p for c in POP_PRIOR.values() for p in c} - set(T.population)
    print('\npopulations left empty:', sorted(empty) if empty else 'none')
    print(T.groupby('compartment').population.nunique().to_string())


if __name__ == '__main__':
    main()
