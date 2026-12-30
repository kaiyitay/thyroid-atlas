"""Supplementary Fig. 6 - the 87 TME states at full resolution.

Fig. 3a-e colours the same UMAPs by the 32 biological populations. Nothing was merged to get there:
this figure keeps every state separate, numbered, and coloured by its population, so the hierarchy
compartment -> population -> state can be read off directly.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *
import json
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
from adjustText import adjust_text
from state_annotation.canonical_population_markers import display_name
from state_annotation.population_layer import POP

COMPS = [('TNK', 'T/NK'), ('Myeloid', 'Myeloid'), ('B', 'B/plasma'), ('Stroma', 'Stroma'),
         ('Endothelial', 'Endothelial')]
S2P = {s: p for c in POP.values() for p, ss in c.items() for s in ss}
PCOL = {}
for c, _ in COMPS:
    PCOL.update(dict(zip(POP[c], many_colors(len(POP[c])))))
num = lambda s: s.split('_')[-1]

O = load_cells()
O['pop'] = O.state.map(S2P)

# Height 165 mm, and the three columns sum to exactly 180 mm, the maximum figure width.
H = 165
fig = newfig(H)
BW, GX, UH = 57, 4.5, 46
pos = [(0, 0), (BW + GX, 0), (2 * (BW + GX), 0), (0, 86), (BW + GX, 86)]
# adjust_text measures through the renderer, so its answer shifts by a pixel or two between runs.
# Solve once and reuse, as in Fig. 2; delete the file to re-solve.
_POS = f'{ROOT}/results/v3_figures/data/figS6_label_pos.json'
_cache = json.load(open(_POS)) if os.path.exists(_POS) else {}
_solved = {}
for k, ((comp, title), (x0, y0)) in enumerate(zip(COMPS, pos)):
    letter(fig, 'abcde'[k], x0, y0)
    states = [s for p in POP[comp] for s in POP[comp][p]]
    text_mm(fig, x0 + 4.5, y0 + 0.4, f'{title}  \u2013  {len(states)} states, {len(POP[comp])} populations',
            fontweight='bold')
    ax = ax_mm(fig, x0 + 1, y0 + 5, BW - 1, UH)
    A = O[(O.state_comp == comp) & O.umapc_1.notna()]
    if len(A) > 90000: A = A.sample(90000, random_state=0)
    col = A['pop'].map(PCOL).fillna('#e3e3e3')
    order = np.argsort(A['pop'].notna().values, kind='stable')
    umap_ax(ax, A.umapc_1.values, A.umapc_2.values, col.values, s=0.3, order=order)
    cen = A[A.state.isin(states)].groupby('state', observed=True)[['umapc_1', 'umapc_2']].median()
    tx = []
    for st, r in cen.iterrows():
        tx.append(ax.text(r.umapc_1, r.umapc_2, num(st), ha='center', va='center', fontsize=5.5,
                          path_effects=[pe.withStroke(linewidth=1.2, foreground='w')]))
    ck = [f'{comp}:{st}' for st in cen.index]
    if all(key in _cache for key in ck):       # 'key', not 'k': k is the panel index of this loop
        for t_, key in zip(tx, ck): t_.set_position(_cache[key])
    else:
        adjust_text(tx, ax=ax, expand=(1.35, 1.5),
                    arrowprops=dict(arrowstyle='-', lw=0.3, color='#888888'))
    _solved.update({key: list(map(float, t_.get_position())) for t_, key in zip(tx, ck)})
    if k == 0: umap_arrows(ax)
    # population key, with the states each contains
    axl = ax_mm(fig, x0 + 1, y0 + UH + 6, BW, 30); axl.axis('off')
    # Myeloid_29 (mast cells) was moved out of the B compartment during curation, after the
    # compartment embeddings were computed, so its 267 cells have no coordinates here and the state
    # carries no number on the UMAP. The key says so rather than leaving a number unaccounted for.
    nshow = {st for st in (s_ for p_ in POP[comp] for s_ in POP[comp][p_]) if st not in set(cen.index)}
    def _key(p_, ss_):
        n_ = ', '.join(num(x) + (' \u2020' if x in nshow else '') for x in ss_)
        return f'{p_}  ({n_})'
    axl.legend(handles=[Patch(facecolor=PCOL[p], lw=0, label=_key(p, ss))
                        for p, ss in POP[comp].items()] + [Patch(facecolor='#e3e3e3', lw=0, label='Unassigned')],
               loc='upper left', ncol=1, labelspacing=0.22,
               handletextpad=0.3, borderaxespad=0, handlelength=1.0, fontsize=6)
    source('abcde'[k], A[['umapc_1', 'umapc_2', 'state', 'pop']].assign(
        state_label=lambda d: d.state.map(ANN_LABEL),
        display_name=lambda d: [display_name(x, ANN_LABEL.get(x, ''), S2P.get(x)) if x in S2P else ''
                                for x in d.state],
        population=lambda d: d['pop'].fillna('Unassigned')).rename_axis('cell').reset_index(),
        f'{title} compartment UMAP at state resolution: the {len(A):,} cells plotted (random subsample '
        f'if > 90,000 of {int((O.state_comp == comp).sum()):,}), the number printed at each state median, '
        f'the state name, and the population that gives the colour. Unassigned (grey): clusters that '
        f'curation did not retain as states.')
json.dump(_solved, open(_POS, 'w'), indent=1)
save(fig, 'FigS6_state_umaps', sub='supp')
print('states', sum(len(ss) for c in POP.values() for ss in c.values()), 'H', H)
