"""Evidence behind the displayed name of each of the 87 microenvironmental states.

Every state is displayed as its parent population plus one representative marker. A finer subtype
name is used only where several canonical markers of that subtype are expressed in the state and
exceed every sibling of the same population that does not share the claim. This script runs that
test and writes the result, including the claims that failed it and the two places where the
automatic verdict was overridden by hand, so the naming decisions are recoverable.

It also reconciles the 90 naming genes with the 87 states.

Output: results/v5_states/table_nomenclature_evidence.tsv
"""
import os, sys
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, f'{ROOT}/scripts')
from state_annotation.canonical_population_markers import SUBTYPE, display_name, naming_genes, state_id

DATA, OUT = f'{ROOT}/results/v3_figures/data', f'{ROOT}/results/v5_states'
F = pd.read_parquet(f'{DATA}/dot_state.parquet').loc['frac']
ANN = pd.read_csv(f'{ROOT}/results/v3_states/annotation/state_annotation.tsv', sep='\t')
LAB = dict(zip(ANN.state, ANN.label))
HI = pd.read_csv(f'{OUT}/table_population_hierarchy.tsv', sep='\t')
S2P = dict(zip(HI.state, HI.population))

# Every subtype the pipeline label claimed beyond its parent population, with the canonical markers
# of that subtype. States whose label claims nothing beyond the population are not tested.
CLAIM = {
    'Th17': (['TNK_12'], ['RORC', 'IL23R', 'IL17A']),
    'peripheral-helper (Tph)': (['TNK_20'], ['MAF', 'PRDM1', 'CXCL13', 'PDCD1']),
    'follicular-helper (Tfh)': (['TNK_9'], ['CXCR5', 'BCL6', 'PDCD1', 'CXCL13']),
    'terminal effector (Temra)': (['TNK_5'], ['FGFBP2', 'GZMH', 'CX3CR1']),
    'tissue-resident memory (Trm)': (['TNK_7'], ['ZNF683', 'ITGAE', 'CXCR6']),
    'NK-like CD8': (['TNK_16'], ['XCL1', 'KLRD1', 'KLRC1']),
    'pre-exhausted': (['TNK_24'], ['TOX', 'PDCD1', 'CD27']),
    'CD56dim NK': (['TNK_22'], ['FCGR3A', 'NKG7', 'KLRD1']),
    'pDC': (['Myeloid_14'], ['LILRA4', 'IRF7', 'GZMB', 'IL3RA']),
    'Langerhans-like DC': (['Myeloid_20'], ['CD207', 'CD1A']),
    'cDC3 / mregDC': (['Myeloid_23'], ['LAMP3', 'FSCN1', 'CCR7']),
    'cDC1': (['Myeloid_28'], ['CLEC9A', 'XCR1']),
    'cDC2': (['Myeloid_4', 'Myeloid_9', 'Myeloid_25'], ['CD1C', 'CLEC10A', 'FCER1A']),
    'classical monocyte': (['Myeloid_1', 'Myeloid_18'], ['CD14', 'FCN1', 'VCAN']),
    'non-classical monocyte': (['Myeloid_13'], ['FCGR3A', 'LST1']),
    'atypical memory B': (['B_14'], ['FCRL5', 'ITGAX', 'ZEB2']),
    'IgG plasma cell': (['B_8'], ['MZB1', 'XBP1', 'IGHG1']),
    'IgA plasma cell': (['B_13'], ['MZB1', 'XBP1', 'IGHA1']),
}
# Where the automatic verdict was not followed, and why.
OVERRIDE = {
    'cDC2': ('retained', 'CD1C and FCER1A are marginally higher in the Langerhans-like state, which '
                         'is itself CD1C-positive; against pDC and cDC1 the three cDC2 states are '
                         'unambiguous (CLEC10A highest, 74%)'),
    'IgA plasma cell': ('retained', 'MZB1 and XBP1 are marginally higher in the IgG plasma state; '
                                    'both states are plasma cells and the isotype is the distinction'),
    'peripheral-helper (Tph)': ('dropped', 'passes only on MAF and PRDM1, neither of which defines '
                                           'the subtype; the Tph definition rests on CXCR5-negative '
                                           'PDCD1-high CXCL13 expression, and PDCD1 and CXCL13 are '
                                           'higher in the follicular-helper-labelled state'),
    'follicular-helper (Tfh)': ('dropped', 'CXCR5 (15%) and BCL6 (20%) fall below the detection '
                                           'threshold; passes only on PDCD1 and CXCL13, which it '
                                           'shares with the exhausted CD8 states'),
    'cDC3 / mregDC': ('dropped', 'canonical markers do support it, but LAMP3+ CCR7+ maturation is '
                                 'reached from both cDC1 and cDC2 and is not a separate lineage'),
    'CD56dim NK': ('dropped', 'the only NK state in the atlas, so the qualifier distinguishes nothing'),
}

rows = []
for claim, (sts, genes) in CLAIM.items():
    pop = S2P[sts[0]]
    others = [x for x in S2P if S2P[x] == pop and x not in sts]
    ev, n = [], 0
    for g in genes:
        if g not in F.columns:
            ev.append(f'{g} not measured'); continue
        f = float(F.loc[sts, g].max())
        o = float(F.loc[others, g].max()) if others else 0.0
        ok = f >= 0.25 and f > o
        n += ok
        ev.append('%s %d%% (sibling max %d%%)%s' % (g, round(100 * f), round(100 * o), ' *' if ok else ''))
    auto = 'retain' if n >= 2 else 'drop'
    ov = OVERRIDE.get(claim)
    final = 'retained' if sts[0] in SUBTYPE else 'dropped'
    rows.append(dict(claim=claim, states=' '.join(state_id(s) for s in sts), population=pop,
                     markers_supporting=f'{n} of {len(genes)}', automatic_verdict=auto,
                     final=final, overridden='yes' if ov else '',
                     reason=(ov[1] if ov else ''), evidence='; '.join(ev)))
E = pd.DataFrame(rows).sort_values(['final', 'claim'])
E.to_csv(f'{OUT}/table_nomenclature_evidence.tsv', sep='\t', index=False)

names = pd.DataFrame([dict(state=s, state_label=LAB.get(s, ''), population=S2P[s],
                           display_name=display_name(s, LAB.get(s, ''), S2P[s]),
                           naming_genes=' '.join(naming_genes(s, LAB.get(s, ''))))
                      for s in sorted(S2P, key=lambda x: (x.rsplit('_', 1)[0], int(x.split('_')[-1])))])
names.to_csv(f'{OUT}/table_state_display_names.tsv', sep='\t', index=False)

ng = names.naming_genes.str.split().map(len)
print('states: %d | naming genes: %d' % (len(names), ng.sum()))
print('states naming more than one gene (programme names, not single markers):')
for _, r in names[ng > 1].iterrows():
    print('   %-12s %-22s %s' % (r.state, r.state_label, r.naming_genes))
print('\nsubtype claims tested: %d | retained %d | dropped %d | hand-overridden %d'
      % (len(E), (E.final == 'retained').sum(), (E.final == 'dropped').sum(), (E.overridden == 'yes').sum()))
print('wrote', f'{OUT}/table_nomenclature_evidence.tsv')
