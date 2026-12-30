"""Sensitivity of the population-level conclusions to moving or dropping the unresolved states.

population_assignment_audit leaves Myeloid_10 and Myeloid_21 where the prior put them because its
two lines of evidence name different alternatives. This rebuilds the whole population layer under
each alternative and reports every population-level number that moves.

Scenarios, all inside the myeloid compartment:
  published mapping         the mapping the manuscript reports
  M10 -> GPNMB+ TAM         Myeloid_10 to its marker argmax, which the per-patient marker test
                            names in 19 of 30 patients
  M10 -> Resident macro.    Myeloid_10 to its profile argmax
  M21 -> Monocyte           Myeloid_21 to its marker argmax, named in 12 of 22 patients
  M21 -> SPP1+ TAM          Myeloid_21 to its profile argmax
  both -> marker argmax     both moved as the marker test says
  both dropped              both removed from the population layer, so no population inherits a
                            state whose identity is unsettled

Per scenario, the two population-level analyses are rerun from the mapping up:
  abundance   paired paratumour-to-primary Wilcoxon over patients, BH across all 32 populations,
              computed exactly as figure_3_tme.py computes it
  association logistic regression of pN1 (N1_strict) on each population signature per SD, adjusted
              as in tcga_data, BH across populations - rebuilding the population signatures
              (population_signatures) and refitting (population_invasion_association) under the
              scenario's mapping

Nothing here writes to the frozen mapping or to the reported outputs: each scenario runs with
POP_MAPPING_OVERRIDE and POP_SUFFIX set, and lands in its own files.

Output: results/v5_states/table_unresolved_conclusion_sensitivity.tsv  every population, scenario
        results/v5_states/table_unresolved_conclusion_summary.tsv      what changes, per scenario
"""
import os, sys, shutil, subprocess, warnings
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from state_annotation.population_layer import POP_PRIOR, P2C_PRIOR, published_mapping
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f'{ROOT}/results/v5_states'
WORK = f'{ROOT}/results/v5_states/sensitivity_mappings'
MIN_CELLS = 50            # figure_3_tme's floor, reproduced so the abundance test is the same test
FDR_MAX = 0.05

SCEN = {
    'published mapping': {},
    'M10 to GPNMB+ TAM': {'Myeloid_10': 'GPNMB+ TAM'},
    'M10 to Resident macrophage': {'Myeloid_10': 'Resident macrophage'},
    'M21 to Monocyte': {'Myeloid_21': 'Monocyte'},
    'M21 to SPP1+ TAM': {'Myeloid_21': 'SPP1+ TAM'},
    'both to marker argmax': {'Myeloid_10': 'GPNMB+ TAM', 'Myeloid_21': 'Monocyte'},
    'both dropped': {'Myeloid_10': None, 'Myeloid_21': None},
    # The mapping the audit procedure itself gives at most of its 2700 parameter settings, read
    # from population_assignment_sensitivity's stability table rather than written out here. It has to be computed: any
    # hard-coded pair goes stale the moment the curator adopts it, leaving a scenario that no
    # longer tests what its name says. Computed, it also moves Myeloid_10, whose published
    # population no grid setting gives.
    'grid modal mapping': 'GRID_MODAL',
    'curated prior, unaudited': 'PRIOR',
}


def grid_modal_moves():
    """Each state whose published population differs from the one most of the 2700 settings give.

    Myeloid_21 is included although the published mapping leaves it out of every population: the
    grid always assigns, so non-aggregation is not an outcome it can express, and leaving the state
    out of this scenario would quietly make the row something other than the grid's own mapping.
    The caption says so.
    """
    S = pd.read_csv(f'{OUT}/table_annotation_stability.tsv', sep='\t')
    pub = published_mapping()
    moves = {}
    for r in S.itertuples():
        if pub.get(r.state) != r.modal_population:
            moves[r.state] = r.modal_population
    return moves


def mapping_file(name, moves):
    if moves == 'GRID_MODAL':
        moves = grid_modal_moves()
        print(f'    grid modal differs from published at: '
              f'{", ".join(f"{s} -> {p}" for s, p in moves.items()) or "nothing"}')
    if moves == 'PRIOR':
        m = {s: p for c in POP_PRIOR.values() for p, ss in c.items() for s in ss}
        moves = {}
    else:
        # The mapping the published results use, resolved exactly as population_layer resolves it.  Reading
        # population_mapping_frozen.tsv by name made the reference scenario a mapping the curator
        # pass (curated_population_mapping) had superseded at three myeloid states, so the reference row disagreed with
        # the primary analysis it is supposed to reproduce.
        m = dict(published_mapping())
    prior = {s: p for c in POP_PRIOR.values() for p, ss in c.items() for s in ss}
    for s, p in moves.items():
        if p is None:
            # the published mapping may already leave this state out of every population
            m.pop(s, None)
        else:
            # the state's own compartment, whether or not the published mapping aggregates it
            comp = P2C_PRIOR[m[s]] if s in m else P2C_PRIOR[prior[s]]
            assert P2C_PRIOR[p] == comp, f'{s} would cross a compartment'
            m[s] = p
    os.makedirs(WORK, exist_ok=True)
    f = f'{WORK}/{name.replace(" ", "_").replace("+", "").replace(".", "")}.tsv'
    pd.DataFrame([dict(state=s, population=p, compartment=P2C_PRIOR[p]) for s, p in m.items()]) \
      .sort_values(['compartment', 'population', 'state']).to_csv(f, sep='\t', index=False)
    return f, m


def abundance(m):
    """figure_3_tme.py's paired paratumour-to-primary test, under the mapping m."""
    from figures.figure_style import load_cells
    TG = {'normal': 'Normal/benign', 'benign_nodule': 'Normal/benign', 'paratumor': 'Paratumour',
          'primary': 'Primary PTC', 'LN_met': 'LN metastasis'}
    O = load_cells()
    O['pop'] = O.state.map(m)
    O['tg'] = O.tissue.map(TG)
    P2C = {p: P2C_PRIOR[p] for p in set(m.values())}
    rows = []
    for c in sorted(set(P2C.values())):
        A = O[(O.state_comp == c) & O.tg.notna()]
        n = A.groupby(['patient', 'tg'], observed=True).size()
        n = n[n >= MIN_CELLS]
        k = (A.groupby(['patient', 'tg', 'pop'], observed=True).size().unstack('pop', fill_value=0)
             .reindex(n.index, fill_value=0))
        PR = k.div(n, axis=0)
        for p in [q for q in POP_PRIOR[c] if P2C.get(q) == c]:
            if p not in PR:
                continue
            w = PR[p].unstack('tg')
            d = w[['Paratumour', 'Primary PTC']].dropna()
            st, pv = stats.wilcoxon(d['Paratumour'], d['Primary PTC']) if len(d) >= 6 else (np.nan, np.nan)
            rows.append(dict(population=p, compartment=c, n_paired=len(d), p=pv,
                             log2FC=np.log2((d['Primary PTC'].mean() + 2e-3) /
                                            (d['Paratumour'].mean() + 2e-3))))
    T = pd.DataFrame(rows).set_index('population')
    T['FDR'] = multipletests(T.p, method='fdr_bh')[1]
    return T


def association(sfx, mapfile):
    env = dict(os.environ, POP_MAPPING_OVERRIDE=mapfile, POP_SUFFIX=sfx)
    for step in ('population_signatures.py', 'population_invasion_association.py'):
        r = subprocess.run([sys.executable, f'{HERE}/{step}'], env=env, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-3000:])
            sys.exit(f'{step} failed under {sfx}')
    A = pd.read_csv(f'{ROOT}/results/v5_association{sfx}/table_association_two_resolutions.tsv',
                    sep='\t')
    A = A[(A.tier == 'population') & (A.endpoint == 'N1_strict')]
    return A.set_index('signature')


def main():
    rows, summ = [], []
    base = None
    for name, moves in SCEN.items():
        f, m = mapping_file(name, moves)
        sfx = '_sens_' + os.path.basename(f)[:-4]
        print(f'--- {name}: {len(m)} states, {len(set(m.values()))} populations', flush=True)
        AB = abundance(m)
        env_backup = os.environ.get('POP_MAPPING_OVERRIDE')
        AS = association(sfx, f)
        for p in sorted(set(m.values())):
            rows.append(dict(scenario=name, population=p, compartment=P2C_PRIOR[p],
                             states_in_population=sum(v == p for v in m.values()),
                             abundance_log2FC=round(AB.log2FC.get(p, np.nan), 3),
                             abundance_FDR=AB.FDR.get(p, np.nan),
                             abundance_significant=bool(AB.FDR.get(p, 1) < FDR_MAX),
                             N1_OR=round(AS.OR.get(p, np.nan), 3) if 'OR' in AS else np.nan,
                             N1_FDR=AS.FDR.get(p, np.nan),
                             N1_significant=bool(AS.FDR.get(p, 1) < FDR_MAX)))
        cur = pd.DataFrame([r for r in rows if r['scenario'] == name]).set_index('population')
        if name == 'published mapping':
            base = cur
        d = dict(scenario=name, populations=len(cur),
                 abundance_significant=int(cur.abundance_significant.sum()),
                 N1_significant=int(cur.N1_significant.sum()))
        if base is not None and name != 'published mapping':
            shared = base.index.intersection(cur.index)
            fa = [p for p in shared if base.abundance_significant[p] != cur.abundance_significant[p]]
            fn = [p for p in shared if base.N1_significant[p] != cur.N1_significant[p]]
            d['abundance_flips'] = '; '.join(
                f'{p} ({"gains" if cur.abundance_significant[p] else "loses"} significance, '
                f'FDR {base.abundance_FDR[p]:.3g} -> {cur.abundance_FDR[p]:.3g})' for p in fa) or 'none'
            d['N1_flips'] = '; '.join(
                f'{p} ({"gains" if cur.N1_significant[p] else "loses"} significance, '
                f'FDR {base.N1_FDR[p]:.3g} -> {cur.N1_FDR[p]:.3g})' for p in fn) or 'none'
            d['max_abs_OR_change'] = round(float((cur.N1_OR[shared] - base.N1_OR[shared]).abs().max()), 3)
            d['population_with_max_OR_change'] = str(
                (cur.N1_OR[shared] - base.N1_OR[shared]).abs().idxmax())
        else:
            d['abundance_flips'] = d['N1_flips'] = '(reference)'
            d['max_abs_OR_change'] = np.nan
            d['population_with_max_OR_change'] = ''
        summ.append(d)

    T = pd.DataFrame(rows)
    T.to_csv(f'{OUT}/table_unresolved_conclusion_sensitivity.tsv', sep='\t', index=False)
    S = pd.DataFrame(summ)
    S.to_csv(f'{OUT}/table_unresolved_conclusion_summary.tsv', sep='\t', index=False)
    with pd.option_context('display.width', 250, 'display.max_colwidth', 100):
        print()
        print(S.to_string(index=False))

    # the per-scenario signatures and association directories are intermediates; the two tables
    # above are the result. The mapping files are kept, small, as the provenance of each scenario.
    for d in os.listdir(f'{ROOT}/results'):
        if d.startswith('v5_association_sens_'):
            shutil.rmtree(f'{ROOT}/results/{d}')
    for f in os.listdir(OUT):
        if f.startswith(('population_signatures_sens_', 'table_population_markers_sens_')):
            os.remove(f'{OUT}/{f}')
    print(f'\nintermediates removed; scenario mappings kept in {os.path.relpath(WORK, ROOT)}')


if __name__ == '__main__':
    main()
