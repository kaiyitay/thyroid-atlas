"""Supplementary Fig. 9 - external recovery of all 103 states, every state labelled.

The full version of the summary in Fig. 3f, turned on its side so that every state carries its
name, and computed on the deduplicated external cohort (the duplicated GSE148673 libraries are
removed, leaving five datasets in four source groups).
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *
from matplotlib.patches import Patch

DD = f'{ROOT}/results/v4_external_dedup'
L = pd.read_csv(f'{DD}/table_external_state_replication_long.tsv', sep='\t')
RP = pd.read_csv(f'{DD}/table_external_state_replication.tsv', sep='\t').set_index('state')
SP = pd.read_csv(f'{DD}/specificity/table_external_specificity.tsv', sep='\t').set_index('state')
spec = SP.recovered_specific.astype(str).eq('True')

CORD = ['Malignant thyrocyte', 'T/NK', 'Myeloid', 'B', 'Plasma', 'Fibroblast', 'Pericyte/SMC', 'Endothelial']
RP['ci'] = RP.compartment.map(CORD.index)
sord = RP.sort_values(['ci', 'pooled_best_AUROC'], ascending=[True, False]).index.tolist()
SRC = ['all external', 'GSE275233', 'GSE264080', 'GSE224719', 'GSE266330']
# accessions only on the axis; what each cohort is goes in the legend, where there is room
SLAB = {'all external': 'Pooled', 'GSE275233': 'GSE275233', 'GSE264080': 'GSE264080',
        'GSE224719': 'GSE224719', 'GSE266330': 'GSE266330'}
SRC = [s for s in SRC if s in set(L.source)]
Hm = L.pivot(index='state', columns='source', values='best_AUROC').reindex(index=sord, columns=SRC)
rep = L.pivot(index='state', columns='source', values='replicated').reindex(index=sord, columns=SRC)

# The same names the rest of the figures use: Fig. 2's annotation for a malignant state, parent
# population plus representative marker for a microenvironmental one (Supp Fig. 7).
MAL = json.load(open(f'{ROOT}/results/v5_states/state_annotation.json'))['states']
_HI = pd.read_csv(f'{ROOT}/results/v5_states/table_population_hierarchy.tsv', sep='\t')
S2P = dict(zip(_HI.state, _HI.population))
from state_annotation.canonical_population_markers import display_name, state_id


def lab(s):
    if s in S2P:
        return display_name(s, ANN_LABEL.get(s, ''), S2P[s])
    nm = MAL[s]['short'] if s in MAL else ANN_LABEL.get(s, '')
    return f'{state_id(s)}  {nm}' if nm else state_id(s)


# Rows are grouped by compartment, each group under its own heading, and the two columns divide at a
# compartment boundary so that no compartment is split between them.
GRP = [(c, [s for s in sord if RP.loc[s, 'compartment'] == c]) for c in CORD]
GRP = [(c, g) for c, g in GRP if g]
CUT = 3                                          # malignant, T/NK and myeloid on the left
COLS = [GRP[:CUT], GRP[CUT:]]

H, RH, CW, HEAD, GAP = 247, 2.6, 5.0, 4.2, 6.0
fig = newfig(H)
Y0 = 20          # no panel letter: the figure is a single panel
BX = [48, 141]                                   # left edge of each heatmap block
for b, (x0, groups) in enumerate(zip(BX, COLS)):
    y = Y0
    for gi, (comp, chunk) in enumerate(groups):
        n = len(chunk)
        text_mm(fig, x0 - 45, y - HEAD + 1.0, f'{comp}  ({n})', fontweight='bold', fontsize=6.5,
                color=COMP_COL[comp])
        ax = ax_mm(fig, x0, y, len(SRC) * CW, n * RH)
        im = ax.imshow(Hm.loc[chunk].values.astype(float), cmap='magma_r', vmin=0.5, vmax=1.0,
                       aspect='auto', interpolation='nearest')
        hatch_na(ax, Hm.loc[chunk].isna().values)
        yy, xx = np.where(rep.loc[chunk].values == True)
        ax.scatter(xx, yy, s=2.0, c='w', lw=0)
        ax.set_yticks(range(n)); ax.set_yticklabels([lab(s) for s in chunk], fontsize=5.4)
        ax.tick_params(axis='y', length=0, pad=2)
        # The source names bracket each column, above the first block and below the last: the
        # lower blocks sit up to 150 mm from the top header, too far to read a column against.
        ax.set_xticks([])
        if gi in (0, len(groups) - 1):
            ax.set_xticks(range(len(SRC)))
            ax.set_xticklabels([SLAB[s] for s in SRC], rotation=90, fontsize=6.5)
            ax.xaxis.set_ticks_position('top' if gi == 0 else 'bottom')
            ax.tick_params(axis='x', length=0, pad=1)
        for sp_ in ax.spines.values(): sp_.set_visible(False)
        # the one-to-one marks, in the gutter right of the heatmap
        axs = ax_mm(fig, x0 + len(SRC) * CW + 1.2, y, 1.8, n * RH)
        axs.imshow([[(0.1, 0.1, 0.1) if bool(spec.get(s, False)) else (1., 1., 1.)] for s in chunk],
                   aspect='auto', interpolation='nearest')
        axs.set_xticks([]); axs.set_yticks([]); clean(axs, ())
        y += n * RH + GAP + HEAD

# keys, in the space the shorter right-hand column leaves
KY = Y0 + sum(len(g) for _, g in COLS[1]) * RH + len(COLS[1]) * (GAP + HEAD) + 6
cbar(fig, im, BX[1] - 45, KY + 3, 30, 2.2, label='Best-cluster AUROC', ticks=[0.5, 0.75, 1.0])
lg = ax_mm(fig, BX[1] - 45, KY + 14, 80, 14); lg.axis('off')
lg.legend(handles=[
    Line2D([], [], marker='o', ls='', mfc='w', mec='k', mew=0.5, ms=3, label='AUROC $\\geq$ 0.80'),
    Patch(facecolor='#1a1a1a', lw=0, label='One-to-one match (FDR < 0.05)'),
    Rectangle((0, 0), 1, 1, fc='w', ec='#9a9a9a', hatch='//////', lw=0.5, label='< 200 compartment cells')],
    loc='upper left', ncol=1, handletextpad=0.5, borderaxespad=0, labelspacing=0.5, fontsize=6.5)
# the six identifier prefixes, defined once
text_mm(fig, BX[1] - 45, KY + 32,
        'State identifiers:  M malignant \u00b7 T T/NK \u00b7 My myeloid \u00b7 B B/plasma\n'
        '\u00b7 St stroma \u00b7 En endothelial', fontsize=6, color=GREY_TXT, linespacing=1.3)

source('a', L.assign(state_name=lambda d: d.state.map(RP.state_name), compartment=lambda d: d.state.map(RP.compartment),
                     recovered_specific=lambda d: d.state.map(spec)),
       'For each of the 103 cellular states and each external source (and the five datasets pooled): the '
       'AUROC of the best-matching external cluster for the frozen top-25 signature, the cells and genes '
       'found, and whether it was recovered (a cluster of >= 20 cells at AUROC >= 0.8). Blank hatched '
       'cells: that source held < 200 cells of the compartment, so the state was not tested there. '
       'recovered_specific: the state was recovered, matched a cluster no other recovered state '
       'claimed, and scored above 1,000 expression-matched random gene sets at FDR < 0.05. The duplicated GSE148673 libraries are excluded.',
       )
save(fig, 'FigS9_external_recovery', sub='supp')
print('states', len(sord), 'recovered', int(RP.pooled_replicated.sum()), 'specific', int(spec.sum()),
      'sources', len(SRC), 'H', H)
