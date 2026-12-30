"""Canonical identity markers per biological population, and the gene behind each state's name.

Supplementary Fig. 7 draws each state's top two or three data-driven markers, so 42 of the 87
microenvironmental states did not display the gene they are named after, and the established
identity genes were absent (FOXP3 and CTLA4 for a Treg, CXCR5 and BCL6 for a Tfh cell). This module
defines the expected markers per population and maps the three non-gene state names (IEG, IgG, IgA)
onto genes. It changes no state label, signature or analysis; it decides only what Supplementary
Fig. 7 displays.

Run as a script, it extends results/v3_figures/data/dot_state.parquet with any of these genes it
does not already carry, computed as in extract_figure_inputs: mean log-normalised expression and
fraction of cells with non-zero counts, per curated state.
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA = f'{ROOT}/results/v3_figures/data'

# Established identity markers, by the population names of the Fig. 3 / Supp Fig. 6 layer.
CANON = {
    # --- T/NK
    'CD4 naive/memory':        ['CCR7', 'SELL', 'LEF1', 'TCF7'],
    'CD4 helper':              ['CXCR5', 'BCL6', 'PDCD1', 'CXCL13', 'MAF', 'CCR6', 'RORC', 'IL17A'],
    'CD4 Treg':                ['FOXP3', 'IL2RA', 'CTLA4', 'IKZF2'],
    'CD8 effector/memory':     ['GZMK', 'CCL5', 'EOMES', 'CD8A'],
    'CD8 exhausted':           ['HAVCR2', 'LAG3', 'TIGIT', 'TOX', 'ENTPD1'],
    'NK cell':                 ['NKG7', 'KLRD1', 'FCGR3A', 'GNLY'],
    'γδ T cell':               ['TRDC', 'TRGC1', 'TRGC2'],
    'ILC':                     ['KIT', 'IL7R', 'RORC'],
    'ISG+ / cycling T':        ['ISG15', 'MX1', 'MKI67', 'TOP2A'],
    # --- myeloid
    'Monocyte':                ['FCN1', 'S100A8', 'VCAN', 'CD14', 'FCGR3A'],
    'Resident macrophage':     ['FOLR2', 'LYVE1', 'MRC1', 'C1QA'],
    'C1Q+ macrophage':         ['C1QA', 'C1QB', 'C1QC', 'APOE'],
    'SPP1+ TAM':               ['SPP1', 'TREM2', 'APOC1'],
    'GPNMB+ TAM':              ['GPNMB', 'TREM2', 'CD9'],
    'Inflammatory macrophage': ['IL1B', 'CXCL9', 'CXCL10', 'CCL4'],
    'Dendritic cell':          ['CD1C', 'CLEC9A', 'XCR1', 'LAMP3', 'FSCN1', 'CCR7', 'LILRA4', 'IRF7', 'CD207'],
    'Cycling myeloid':         ['MKI67', 'TOP2A'],
    'Mast cell':               ['KIT', 'TPSAB1', 'CPA3', 'MS4A2'],
    # --- B / plasma
    'Naive/activated B':       ['MS4A1', 'IGHD', 'FCER2', 'CD19'],
    'Memory B':                ['CD27', 'TNFRSF13B', 'AIM2', 'FCRL5', 'ITGAX', 'TBX21'],
    'Germinal-centre B':       ['RGS13', 'AICDA', 'BCL6', 'LMO2'],
    'Plasma cell':             ['MZB1', 'JCHAIN', 'XBP1', 'PRDM1', 'IGHG1', 'IGHA1'],
    # --- stroma
    'Fibroblast':              ['LUM', 'DCN', 'PDGFRA', 'APOD', 'CFD'],
    'Inflammatory CAF':        ['CFD', 'CXCL12', 'C3', 'PI16'],
    'Myofibroblastic CAF':     ['CTHRC1', 'POSTN', 'FAP', 'MMP11', 'ACTA2'],
    'Pericyte':                ['RGS5', 'NOTCH3', 'HIGD1B', 'KCNJ8'],
    'Smooth muscle':           ['MYH11', 'CNN1', 'ACTA2', 'DES'],
    # --- endothelium
    'Arterial EC':             ['GJA5', 'HEY1', 'SEMA3G', 'EFNB2'],
    'Capillary EC':            ['CA4', 'RGCC', 'CD36'],
    'Venous EC':               ['ACKR1', 'SELE', 'IL33', 'VCAM1'],
    'Angiogenic/tip EC':       ['ESM1', 'APLN', 'KDR', 'PGF', 'CXCR4'],
    'Lymphatic EC':            ['PROX1', 'PDPN', 'CCL21', 'LYVE1'],
}

# State names that are not gene symbols, or whose gene needs spelling out.
NAME_GENE = {'CD8_Tem_GZMK-IEG': ['GZMK', 'FOS'], 'Macro_IEG': ['FOS', 'JUN', 'EGR1'],
             'PC_IgG': ['IGHG1'], 'PC_IgA': ['IGHA1'], 'B_naive_IGHD': ['IGHD']}

# Genes the implemented exclusion pattern lets through. '^(MT-|RP[SL]\\d|IG[HKL][VDJC]|HLA-)' needs a
# digit after RPS/RPL, so RPLP0/1/2 escape it, and it matches only the V, D, J and C segments, so the
# isotype constant genes IGHM, IGHA*, IGHG* escape as well. They are dropped from the discovered
# markers here rather than re-running marker detection, which would rename states. IGHG1 and IGHA1
# are still shown where they are the point, as the markers of IgG and IgA plasma cells.
LEAKED = ('RPLP0', 'RPLP1', 'RPLP2', 'IGHM', 'IGHA1', 'IGHA2', 'IGHG1', 'IGHG2', 'IGHG3', 'IGHG4',
          'IGHE', 'MTRNR2L1', 'MTRNR2L8', 'MTRNR2L12')


# ---------------------------------------------------------------- display nomenclature
# A state is named for its parent population and one representative marker ("T12  KLRB1+ CD4
# helper T"). A finer subtype name is used only where several canonical markers of that subtype are
# expressed in the state and exceed every sibling of the same population that does not share the
# claim; state_nomenclature_evidence.py computes that test and writes the evidence table. Names that
# the test cannot support - Th17, peripheral-helper, follicular-helper, NK-like CD8, pre-exhausted,
# mregDC - are dropped to population plus marker. The naming gene is representative, not necessarily
# unique to the state nor its highest expressor.
SUBTYPE = {
    # retained: canonical markers support a subtype finer than the population
    'TNK_5': 'terminal effector CD8 T',          # FGFBP2 76%, GZMH 84%, CX3CR1 32%, all highest
    'Myeloid_14': 'pDC',                         # LILRA4 85%, IRF7 93%, GZMB 93%, IL3RA 77%
    'Myeloid_20': 'Langerhans-like DC',          # CD207 61%, CD1A 71%, both highest
    'Myeloid_28': 'cDC1',                        # CLEC9A 85%, XCR1 53%
    'Myeloid_4': 'cDC2', 'Myeloid_9': 'cDC2', 'Myeloid_25': 'cDC2',
    #   cDC2 is kept although the automatic test fails it: CD1C and FCER1A are marginally higher in
    #   the Langerhans-like state, which is itself CD1C-positive. Against pDC and cDC1 the three
    #   cDC2 states are unambiguous (CLEC10A 74% and highest).
    'Myeloid_1': 'classical monocyte', 'Myeloid_18': 'classical monocyte',
    'Myeloid_13': 'non-classical monocyte',      # FCGR3A 87%, LST1 98%
    'B_14': 'atypical memory B',                 # FCRL5 64%, ITGAX 47%, ZEB2 58%
    'B_8': 'IgG plasma cell', 'B_13': 'IgA plasma cell',
    #   IgA passes on IGHA1 (91%) alone, MZB1 and XBP1 being marginally higher in the IgG state;
    #   both are plasma cells and the isotype is the distinction, so both names are kept.
}
# Dropped, with the reason, so the decision is recoverable:
#   TNK_12  Th17            RORC 7%, IL17A 2.6%, IL23R 6.4%; KLRB1 alone does not define Th17
#   TNK_20  Tph             passes only on MAF and PRDM1, which are not subtype-defining
#   TNK_9   Tfh             CXCR5 15%, BCL6 20%; passes only on PDCD1 and CXCL13, shared with CD8 Tex
#   TNK_7   Trm             ITGAE 34% and CXCR6 40% do support it, but the state sits in the
#                           CD8 effector/memory population and the finer name was not needed
#   TNK_16  NK-like CD8     XCL1 alone; KLRD1 higher in a sibling
#   TNK_24  pre-exhausted   TOX, PDCD1 and CD27 all lower than the exhausted state beside it
#   TNK_22  CD56dim NK      the only NK state, so the qualifier distinguishes nothing
#   Myeloid_23  cDC3/mregDC markers do support it, but it is a maturation state of cDC1 and cDC2
#                           rather than a lineage, so it is named for its marker

# The same subtype names in running-text (plural) form, for figure axes and body text.
SUBTYPE_TEXT = {'terminal effector CD8 T': 'terminal effector CD8 T cells',
                'pDC': 'pDCs', 'Langerhans-like DC': 'Langerhans-like DCs', 'cDC1': 'cDC1s',
                'cDC2': 'cDC2s', 'classical monocyte': 'classical monocytes',
                'non-classical monocyte': 'non-classical monocytes',
                'atypical memory B': 'atypical memory B cells',
                'IgG plasma cell': 'IgG plasma cells', 'IgA plasma cell': 'IgA plasma cells'}

# Where a state's running-text noun differs from the population's own name (PTEXT in figure_style).
NOUN_TEXT = {'SPP1+ TAM': 'macrophages', 'GPNMB+ TAM': 'macrophages'}

# Compact population nouns for figure rows; PTEXT in figure_style carries the running-text forms.
NOUN = {
    'CD4 naive/memory': 'CD4 naive/memory T', 'CD4 helper': 'CD4 helper T', 'CD4 Treg': 'Treg',
    'CD8 effector/memory': 'CD8 effector/memory T', 'CD8 exhausted': 'CD8 exhausted T',
    'NK cell': 'NK cell', '\u03b3\u03b4 T cell': '\u03b3\u03b4 T cell', 'ILC': 'ILC',
    'ISG+ / cycling T': 'ISG+/cycling T', 'Monocyte': 'monocyte',
    'Resident macrophage': 'resident macrophage', 'C1Q+ macrophage': 'C1Q+ macrophage',
    # The two TAM populations keep their names at the population layer; their states read as
    # macrophages, so that the row name carries a marker and a cell type rather than repeating the
    # population's own marker back at it.
    'SPP1+ TAM': 'macrophage', 'GPNMB+ TAM': 'macrophage',
    'Inflammatory macrophage': 'inflammatory macrophage', 'Dendritic cell': 'dendritic cell',
    'Cycling myeloid': 'cycling myeloid', 'Mast cell': 'mast cell',
    'Naive/activated B': 'naive/activated B', 'Memory B': 'memory B',
    'Germinal-centre B': 'germinal-centre B', 'Plasma cell': 'plasma cell',
    'Fibroblast': 'fibroblast', 'Inflammatory CAF': 'inflammatory CAF',
    'Myofibroblastic CAF': 'myofibroblastic CAF', 'Pericyte': 'pericyte',
    'Smooth muscle': 'smooth muscle', 'Arterial EC': 'arterial EC', 'Capillary EC': 'capillary EC',
    'Venous EC': 'venous EC', 'Angiogenic/tip EC': 'angiogenic/tip EC', 'Lymphatic EC': 'lymphatic EC',
}
NOPLUS = {'IgG', 'IgA', 'IgM'}          # isotypes and programmes, not surface markers
PREFIX = {'Malignant': 'M', 'Endothelial': 'En', 'Myeloid': 'My', 'Stroma': 'St', 'TNK': 'T', 'B': 'B'}


def state_id(state):
    stem, n = state.rsplit('_', 1)
    return f'{PREFIX.get(stem, stem)}{n}'


def marker_of(label):
    """The representative marker of a pipeline label, and any programme qualifier after it.

    Two states are named for an immediate-early programme rather than for a marker alone
    (CD8_Tem_GZMK-IEG, Macro_IEG); the programme becomes a trailing qualifier, so that every
    displayed name is still a marker and a population."""
    m = label.rsplit('_', 1)[-1] if label else ''
    suffix = ''
    if m.endswith('IEG'):
        suffix = ', immediate-early'
        m = m[:-3].rstrip('-')
    return (m if m and not m.isdigit() and m.upper() == m else ''), suffix


def _redundant(mark, noun):
    """True when the population name already carries this marker (C1QC against 'C1Q+ macrophage')."""
    ml = mark.lower()
    return any(ml.startswith(t) or t.startswith(ml)
               for t in (w.strip('+,/') for w in noun.lower().split()) if t and t[0].isalpha()
               and any(c.isdigit() for c in t) or t == ml)


def noun_for(state, pop):
    return SUBTYPE.get(state) or NOUN.get(pop, (pop or '').lower())


_TOPMARK = None


def _top_markers(state):
    """The state's two top markers, for a state that belongs to no population."""
    global _TOPMARK
    if _TOPMARK is None:
        import json
        _TOPMARK = json.load(open(f'{ROOT}/results/v3_states/state_markers_v3c.json'))
    return _TOPMARK.get(state, [])


def display_name(state, label, pop, with_id=True):
    """'T12  KLRB1+ CD4 helper T' - parent population and one representative marker.

    With pop None the state belongs to no population and there is no population noun, so the
    state is named by its two top markers instead, the rule Supplementary Table S5a uses.
    """
    if pop is None:
        m = _top_markers(state)
        stem = '/'.join(m[:2]) if m else (label or state)
        return f'{state_id(state)}  {stem}' if with_id else stem
    noun = noun_for(state, pop)
    mark, suffix = marker_of(label)
    if not mark or _redundant(mark, noun):
        lab = noun
    else:
        lab = f'{mark} {noun}' if mark in NOPLUS else f'{mark}+ {noun}'
    lab = lab[0].upper() + lab[1:] + suffix
    return f'{state_id(state)}  {lab}' if with_id else lab


def naming_genes(state, label):
    """The gene(s) a state is named after, as symbols."""
    if label in NAME_GENE:
        return NAME_GENE[label]
    g = label.rsplit('_', 1)[-1] if label else ''
    return [g] if g and g.isupper() and not g.isdigit() else []


def wanted_genes(states, labels, pops):
    """Every gene Supplementary Fig. 7 may need: naming genes plus the canonical panels in play."""
    out = []
    for s in states:
        out += naming_genes(s, labels.get(s, ''))
    for p in dict.fromkeys(pops.get(s, '') for s in states):
        out += CANON.get(p, [])
    return list(dict.fromkeys(g for g in out if g))


if __name__ == '__main__':
    import scanpy as sc
    HI = pd.read_csv(f'{ROOT}/results/v5_states/table_population_hierarchy.tsv', sep='\t')
    POPS = dict(zip(HI.state, HI.population))
    ANN = pd.read_csv(f'{ROOT}/results/v3_states/annotation/state_annotation.tsv', sep='\t')
    LAB = dict(zip(ANN.state, ANN.label))
    DOT = pd.read_parquet(f'{DATA}/dot_state.parquet')
    cells = pd.read_parquet(f'{DATA}/cells.parquet', columns=['state'])
    states = sorted(set(cells.state.astype(str)) - {'', 'nan'})

    need = [g for g in wanted_genes(states, LAB, POPS) if g not in DOT.columns]
    print('genes already present: %d | to add: %d' % (DOT.shape[1], len(need)), flush=True)
    if not need:
        sys.exit(0)
    A = sc.read_h5ad(f'{ROOT}/data/processed/v3/scrna_atlas_v2.h5ad', backed='r')
    need = [g for g in need if g in A.var_names]
    print('of those, in the atlas: %d' % len(need), flush=True)
    sub = A[:, need].to_memory()
    X = sub.X.toarray() if hasattr(sub.X, 'toarray') else np.asarray(sub.X)
    E = pd.DataFrame(X, index=sub.obs_names, columns=need)
    g = cells.state.astype(str).reindex(E.index)
    g = g[(g != '') & (g != 'nan')]
    E = E.loc[g.index]
    mean = E.groupby(g.values).mean(); frac = (E > 0).groupby(g.values).mean()
    add = pd.concat({'mean': mean, 'frac': frac})
    add = add.reindex(DOT.index)                      # same (level, state) row order
    OUT = pd.concat([DOT, add], axis=1)
    assert OUT.shape[0] == DOT.shape[0] and not OUT.columns.duplicated().any()
    OUT.to_parquet(f'{DATA}/dot_state.parquet')
    print('dot_state.parquet: %d -> %d genes' % (DOT.shape[1], OUT.shape[1]))
