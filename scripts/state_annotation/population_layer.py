"""The middle tier of the atlas: compartment -> biological population -> cellular state.

Nothing is merged away: every one of the 87 microenvironmental states keeps its identity and its
number, and this file records only which population each belongs to.

Populations are the existing state families, refined where the state markers support it:
  - NK, gamma-delta T and ILC are separated out of one 'NK/ILC/gdT' family (TNK_22, TNK_15, TNK_25);
  - inflammatory and myofibroblastic CAFs are separated (Stroma_5 against Stroma_1 and Stroma_10);
  - the macrophage and dendritic-cell programmes carrying the tumour biology are named in their own
    right: SPP1+ and GPNMB+ TAM, FOLR2+ resident, CXCL9+ and ISG+ inflammatory, LAMP3+ DC.
Everything else keeps its family grouping.

Output: results/v5_states/population_hierarchy.{json,tsv}
"""
import os, sys, json
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import ANN_LABEL, ANN_FAMILY, TIERS, ROOT

OUT = f'{ROOT}/results/v5_states'
os.makedirs(OUT, exist_ok=True)

# state -> population, as curated from the published taxonomies cited below. This is the PRIOR:
# it is a manual, literature-guided assignment, not a computed one. population_assignment_audit audits every entry of it
# against marker and profile evidence and freeze_population_mapping freezes the result; from then on POP below is the
# frozen mapping read from results/v5_states/population_mapping_frozen.tsv, and this dictionary is
# only its starting point. Order within each compartment is the order populations are drawn.
POP_PRIOR = {
 'TNK': {
   'CD4 naive/memory':     ['TNK_1', 'TNK_4', 'TNK_11', 'TNK_13', 'TNK_17'],
   'CD4 helper':           ['TNK_9', 'TNK_12', 'TNK_20'],
   'CD4 Treg':             ['TNK_2', 'TNK_10'],
   'CD8 effector/memory':  ['TNK_5', 'TNK_6', 'TNK_7', 'TNK_8', 'TNK_14', 'TNK_16'],
   'CD8 exhausted':        ['TNK_3', 'TNK_24'],
   'NK cell':              ['TNK_22'],
   'γδ T cell':            ['TNK_15'],
   'ILC':                  ['TNK_25'],
   'ISG+ / cycling T':     ['TNK_18', 'TNK_19', 'TNK_21'],
 },
 'Myeloid': {
   'Monocyte':                ['Myeloid_1', 'Myeloid_13', 'Myeloid_18', 'Myeloid_26'],
   'Resident macrophage':     ['Myeloid_3', 'Myeloid_5', 'Myeloid_21'],
   'C1Q+ macrophage':         ['Myeloid_10', 'Myeloid_16'],
   'SPP1+ TAM':               ['Myeloid_8'],
   'GPNMB+ TAM':              ['Myeloid_6'],
   'Inflammatory macrophage': ['Myeloid_2', 'Myeloid_7', 'Myeloid_11', 'Myeloid_22', 'Myeloid_27'],
   'Dendritic cell':          ['Myeloid_4', 'Myeloid_9', 'Myeloid_14', 'Myeloid_20', 'Myeloid_23',
                               'Myeloid_25', 'Myeloid_28'],
   'Cycling myeloid':         ['Myeloid_12'],
   'Mast cell':               ['Myeloid_29'],
 },
 'B': {
   'Naive/activated B':  ['B_1', 'B_3', 'B_5', 'B_12'],
   'Memory B':           ['B_10', 'B_14'],
   'Germinal-centre B':  ['B_7', 'B_11'],
   'Plasma cell':        ['B_8', 'B_13'],
 },
 'Stroma': {
   'Inflammatory CAF':     ['Stroma_5'],
   'Myofibroblastic CAF':  ['Stroma_1', 'Stroma_10'],
   'Fibroblast':           ['Stroma_3', 'Stroma_7', 'Stroma_15'],
   'Pericyte':             ['Stroma_0', 'Stroma_2', 'Stroma_6', 'Stroma_13', 'Stroma_14'],
   'Smooth muscle':        ['Stroma_8', 'Stroma_9', 'Stroma_12'],
 },
 'Endothelial': {
   'Arterial EC':       ['Endothelial_8', 'Endothelial_9', 'Endothelial_10'],
   'Capillary EC':      ['Endothelial_0', 'Endothelial_6'],
   'Venous EC':         ['Endothelial_5', 'Endothelial_7', 'Endothelial_11', 'Endothelial_14'],
   'Angiogenic/tip EC': ['Endothelial_3', 'Endothelial_12', 'Endothelial_13', 'Endothelial_16'],
   'Lymphatic EC':      ['Endothelial_1'],
 },
}

# Population names and canonical markers follow the established single-cell literature rather than
# this atlas's own ranking: the thyroid atlases of Pu et al. 2021 (Nat Commun 12:6058) and Loberg
# et al. 2026 (JCI Insight 11:e191990); the pan-cancer T-cell and myeloid references of Zheng et al.
# 2021 (Science 374:abe6474) and Cheng et al. 2021 (Cell 184:792); the CAF schemes of Elyada et al.
# 2019 (Cancer Discov 9:1102) and Cords et al. 2023 (Nat Commun 14:4294); and the endothelial
# taxonomy of Goveia et al. 2020 (Cancer Cell 37:21). Markers are taken from those sources and
# checked for expression here; an established marker is kept even where another gene ranks higher.
MARKERS = {
 'CD4 naive/memory': ['CCR7', 'SELL'], 'CD4 helper': ['CXCL13', 'CD40LG'],   # CD40LG added 25 Dec 2026: CXCL13
 # alone leaves TNK_12 (CXCL13 3%) with no marker of its own population, and is in fact highest in
 # the CD8 exhausted population; CD40LG is a canonical CD4 gene (Zheng et al.), is highest in this
 # population among the T/NK populations, and is detected in 23-35% of all three of its states.
 'CD4 Treg': ['FOXP3'],
 'CD8 effector/memory': ['CD8A', 'GZMK'], 'CD8 exhausted': ['PDCD1', 'LAG3'], 'NK cell': ['KLRF1'],
 'γδ T cell': ['TRDC'], 'ILC': ['KIT'], 'ISG+ / cycling T': ['ISG15', 'MKI67'],
 'Monocyte': ['FCN1', 'S100A8'], 'Resident macrophage': ['FOLR2', 'MARCO'], 'SPP1+ TAM': ['SPP1'], 'GPNMB+ TAM': ['GPNMB'],
 'C1Q+ macrophage': ['C1QA', 'APOE'],
 'Inflammatory macrophage': ['IL1B', 'CXCL9'], 'Dendritic cell': ['CD1C', 'CLEC9A', 'LAMP3', 'LILRA4'],   # LILRA4 added 25 Dec 2026: the
 # pDC state Myeloid_14 expresses none of the other three (CD1C 0%, CLEC9A 0%, LAMP3 1%) and LILRA4
 # in 85% of its cells, so without it one of the seven states carries no marker of its own population
 'Cycling myeloid': ['STMN1'],
 'Mast cell': ['TPSAB1'],
 'Naive/activated B': ['MS4A1', 'IGHD'], 'Memory B': ['BANK1'], 'Germinal-centre B': ['RGS13'],
 'Plasma cell': ['MZB1'],
 'Inflammatory CAF': ['CFD'], 'Myofibroblastic CAF': ['CTHRC1', 'POSTN'], 'Fibroblast': ['LUM'],
 'Pericyte': ['RGS5'], 'Smooth muscle': ['MYH11'],
 'Arterial EC': ['GJA5'], 'Capillary EC': ['CA4'], 'Venous EC': ['ACKR1'],
 'Angiogenic/tip EC': ['ESM1', 'COL4A1', 'INSR'],   # COL4A1 and INSR added 25 Dec 2026: ESM1,
 # the published tip-cell marker, reaches only 10-55% of cells across the four states, while COL4A1
 # (97-99%) and INSR (79-97%) are near-universal; all three are tip-cell genes of Goveia et al.
 'Lymphatic EC': ['CCL21'],
}

# The published mapping is curated_population_mapping's, which is freeze_population_mapping's frozen mapping with the six assignments the
# curator set by hand on 26 Dec 2026 applied (four of them changes). The frozen file is still
# written by freeze_population_mapping and is still what the sensitivity analyses compare against; it is used here only
# if curated_population_mapping has not run.
#
# POP_MAPPING_OVERRIDE lets unresolved_state_conclusion_sensitivity run the whole population layer under an alternative mapping - one
# of the unresolved states moved, or both dropped - without touching the published file. Unset in
# every ordinary run.
_FINAL = f'{ROOT}/results/v5_states/population_mapping_final.tsv'
FROZEN = os.environ.get('POP_MAPPING_OVERRIDE',
                        _FINAL if os.path.exists(_FINAL)
                        else f'{ROOT}/results/v5_states/population_mapping_frozen.tsv')

# States the mapping leaves out of every named population. Empty since Myeloid_21 was assigned to
# monocyte on 28 Dec 2026 (curated_population_mapping), so all 87 TME states are aggregated. The mechanism is kept
# because the sensitivity analyses still score mappings that set a state aside: population
# abundances are shares of ALL cells of the parent compartment, so an unaggregated state does
# not change any other population's denominator.
UNAGGREGATED = {}


def _load():
    """The frozen mapping if freeze_population_mapping has written one, else the curated prior.

    Population order, and the order of states within a population, follow the prior, so that
    freezing cannot silently reorder a figure's rows."""
    if not os.path.exists(FROZEN):
        return POP_PRIOR, 'prior (unaudited)'
    f = pd.read_csv(FROZEN, sep='\t')
    if 'aggregated' in f.columns:                 # curated_population_mapping's file marks the unaggregated states
        f = f[f.aggregated.astype(bool)]
    m = dict(zip(f.state, f.population))
    out = {c: {p: [] for p in pops} for c, pops in POP_PRIOR.items()}
    for c, pops in POP_PRIOR.items():
        for p, ss in pops.items():
            for s in ss:
                if s not in m:        # a state the mapping drops (unresolved_state_conclusion_sensitivity's exclusion scenario only)
                    continue
                out[P2C_PRIOR[m[s]]][m[s]].append(s)
    src = ('final (curator, curated_population_mapping)' if FROZEN.endswith('population_mapping_final.tsv')
           else 'frozen (freeze_population_mapping)' if FROZEN.endswith('population_mapping_frozen.tsv')
           else f'override: {FROZEN}')
    return {c: {p: ss for p, ss in pops.items() if ss} for c, pops in out.items()}, src


P2C_PRIOR = {p: c for c, v in POP_PRIOR.items() for p in v}
POP, POP_SOURCE = _load()


def published_mapping():
    """The state -> population mapping the published results use, as a plain dict.

    The sensitivity scripts (population_assignment_sensitivity, unresolved_state_conclusion_sensitivity) need the same mapping this module resolves for every
    other analysis, and resolved the same way: the curator file when it exists, else the freeze,
    else the prior, with the states that are retained but not aggregated left out.  They used to
    read population_mapping_frozen.tsv by name, which silently became a different mapping from the
    published one when curated_population_mapping wrote the curator file.  Reading it from here instead means the two
    cannot drift apart again.

    POP_MAPPING_OVERRIDE is honoured, so a scenario run still sees its own mapping.
    """
    return {s: p for pops in POP.values() for p, ss in pops.items() for s in ss}


if __name__ == '__main__':
    good = set(TIERS.index[TIERS.tier.isin(['robust', 'provisional'])]) - \
           set(TIERS.index[TIERS.comp.isin(['Malignant', 'Malignant_ATC'])])
    listed = {s for c in POP.values() for v in c.values() for s in v}
    missing = good - listed - set(UNAGGREGATED)
    assert not missing, f'states with no population: {sorted(missing)}'
    for s in sorted(set(UNAGGREGATED) & good):
        print(f'retained but NOT aggregated into a population: {s} ({UNAGGREGATED[s]})')
    assert not (listed - good), f'populations list a non-curated state: {sorted(listed - good)}'
    rows = []
    for comp, pops in POP.items():
        for i, (pop, states) in enumerate(pops.items()):
            for s in states:
                rows.append(dict(compartment=comp, population=pop, population_order=i, state=s,
                                 state_number=int(s.split('_')[-1]), state_label=ANN_LABEL[s],
                                 original_family=ANN_FAMILY[s],
                                 population_markers='/'.join(MARKERS[pop])))
    T = pd.DataFrame(rows)
    T.to_csv(f'{OUT}/table_population_hierarchy.tsv', sep='\t', index=False)
    json.dump({'populations': {c: {p: s for p, s in v.items()} for c, v in POP.items()},
               'markers': MARKERS}, open(f'{OUT}/population_hierarchy.json', 'w'), indent=1)
    print(f'{len(T)} states in {T.population.nunique()} populations across {T.compartment.nunique()} compartments')
    print(T.groupby('compartment', sort=False).agg(states=('state', 'size'), populations=('population', 'nunique')))
