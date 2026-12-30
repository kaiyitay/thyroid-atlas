"""Supplementary Fig. 11 - the 32 TME populations, before and after subtype adjustment.

Panel a is the population-level forest; Fig. 5c-d carry the state-level ones, so the main figure is
at one resolution throughout and the coarser population read of the same result is kept here in
full. Both forests are drawn from the subtype-attenuation tables, states from
subtype_attenuation.py and populations from population_subtype_attenuation.py.

Panel b asks the one question the state-by-state view does not make easy to read: whether the
subtype dependence falls differently on different compartments.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *

ATT = f'{ROOT}/results/v4_attenuation'
EP, SUBN = 'N1_strict', 'published BRS'
A = pd.read_csv(f'{ATT}/table_attenuation_all_states.tsv', sep='\t')
A = A[(A.endpoint == EP) & (A.subtype_measure == SUBN)].set_index('state')
BC = pd.read_csv(f'{ATT}/table_attenuation_by_compartment.tsv', sep='\t')
BC = BC[(BC.endpoint == EP) & (BC.subtype_measure == SUBN)]
_H = pd.read_csv(f'{ROOT}/results/v5_states/table_population_hierarchy.tsv', sep='\t')
S2P = dict(zip(_H.state, _H.population))
comp_of = lambda k: str(A.compartment.get(k, '')).replace('TNK', 'T/NK')
lab_of = lambda k: bio_label(k, S2P, with_id=True)

H = 176
fig = newfig(H)

PA_ALL = pd.read_csv(f'{ROOT}/results/v5_association/table_population_attenuation.tsv', sep='\t')
assert 'Malignant family' not in set(PA_ALL.tier), 'the withdrawn family tier is back in population_subtype_attenuation'
PLIST_ORDER = list(_H.drop_duplicates('population').population)          # the Fig. 3 order
PCOMP = {'TNK': 'T/NK', 'Myeloid': 'Myeloid', 'B': 'B', 'Stroma': 'Fibroblast',
         'Endothelial': 'Endothelial'}
pcol = lambda k, r: COMP_COL.get('Plasma' if k == 'Plasma cell' else
                                 ('Pericyte/SMC' if k in ('Pericyte', 'Smooth muscle')
                                  else PCOMP.get(r.compartment, r.compartment)), '#777')
P = PA_ALL[PA_ALL.tier == 'TME population'].copy()
P['ord'] = [PLIST_ORDER.index(x) if x in PLIST_ORDER else 99 for x in P.population]
P = P.sort_values('ord', ascending=False).set_index('population')        # Fig. 3 order, top down

ax = ax_mm(fig, 62, 14, 52, 104)
letter(fig, 'a', 0, 8)
yy = np.arange(len(P))
ax.axvline(1, color=GREY_TXT, lw=0.5, zorder=0)
cols = [pcol(k, r) for k, r in P.iterrows()]
for i, (k, r) in enumerate(P.iterrows()):
    ax.plot([r.lo_base, r.hi_base], [i + 0.17] * 2, color=cols[i], lw=0.7, solid_capstyle='butt')
    ax.plot([r.lo_adj, r.hi_adj], [i - 0.17] * 2, color=GREY_TXT, lw=0.7, solid_capstyle='butt')
ax.scatter(P.OR_base, yy + 0.17, s=9, lw=0.25, edgecolor='w', zorder=4, color=cols, marker='o')
ax.scatter(P.OR_adj, yy - 0.17, s=9, lw=0.5, zorder=4, facecolor='w', edgecolor=GREY_TXT, marker='D')
labs = [f'{k}{"  *" if r.FDR_base < 0.05 else ""}' for k, r in P.iterrows()]
ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=6.4)
swatch_labels(ax, labs, cols, axis='y', size=2.6)
ax.set_ylim(-0.8, len(P) - 0.2)
ax.set_xscale('log'); ax.set_xlim(0.45, 4.2)
ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels(['0.5', '1', '2', '4']); ax.minorticks_off()
ax.set_xlabel('pN1 odds ratio per SD (95% CI)')
ax.legend(handles=[Line2D([], [], marker='o', ls='', ms=3.0, mfc='#555', mec='w', mew=0.25,
                          label='Base model'),
                   Line2D([], [], marker='D', ls='', ms=2.8, mfc='w', mec=GREY_TXT, mew=0.5,
                          label='Subtype-adjusted')],
          loc='lower right', bbox_to_anchor=(1.03, 1.004), ncol=2, fontsize=6.4, columnspacing=0.8)
clean(ax)
source('a', PA_ALL[['population', 'tier', 'compartment', 'n', 'n_pos', 'n_genes', 'OR_base',
                    'lo_base', 'hi_base', 'p_base', 'FDR_base', 'OR_adj', 'lo_adj', 'hi_adj',
                    'p_adj', 'FDR_adj', 'relative_attenuation_pct']],
       'All 32 TME populations of Fig. 3, before and after adjustment for the '
       'subtype score, on the identical patients. No selection is applied. One BH family over the '
       '32, declared separately from the 103-state and 119-signature families. *, FDR < 0.05 in '
       'the base model; %d of 32 are significant at base and %d after adjustment.'
       % ((P.FDR_base < 0.05).sum(), (P.FDR_adj < 0.05).sum()))

# ============================================================ b. the same attenuation by compartment
BY = 132
ax = ax_mm(fig, 36, BY, 64, 34)
letter(fig, 'b', 0, BY - 6)
B = BC.copy()
B['comp'] = B.compartment.replace({'TNK': 'T/NK'})
B = B.sort_values('median_attenuation_pct')
yy = np.arange(len(B))
ax.barh(yy, B.median_attenuation_pct, height=0.62,
        color=[COMP_COL.get(c, '#777') for c in B.comp], lw=0)
# The 67% point estimate on its own reads as far better determined than it is: resampling patients
# and rerunning the whole pipeline puts it anywhere between a third and complete attenuation. The
# band is drawn so that the point estimate is never read without it.
BT = pd.read_csv(f'{ATT}/table_attenuation_bootstrap.tsv', sep='\t')
BT = BT[(BT.endpoint == EP) & (BT.subtype_measure == SUBN)].iloc[0]
med = A[A.FDR_base < 0.05].relative_attenuation_pct.median()
ax.axvspan(BT.boot_lo95, BT.boot_hi95, color='#000000', alpha=0.07, lw=0, zorder=0)
ax.axvline(100, color=GREY_TXT, lw=0.5, ls=(0, (3, 2)), zorder=1)
ax.axvline(med, color='k', lw=0.7, zorder=1)
for i, (_, r) in enumerate(B.iterrows()):
    ax.text(r.median_attenuation_pct + 2.5, i, f'{r.n_states}', va='center', fontsize=6.2,
            color=GREY_TXT)
text_mm(fig, 100.8, BY - 1.4, 'states', fontsize=5.8, color=GREY_TXT)
ax.set_yticks(yy)
ax.set_yticklabels([COMP_SHORT.get(c, c) for c in B.comp], fontsize=6.6)
ax.set_ylim(-0.7, len(B) - 0.3)
ax.set_xlim(0, 118)
ax.set_xlabel('Median attenuation (%)')
clean(ax)
source('b', B[['comp', 'n_states', 'median_attenuation_pct', 'median_OR_base', 'median_OR_adj']],
       'Median relative attenuation of the base log odds ratio after subtype adjustment, by '
       'compartment, among states significant at base. Numerals give the states per compartment; the '
       'solid line is the overall median and the dashed line complete attenuation.')

save(fig, 'FigS11_state_attenuation', sub='supp')
print(f'populations {len(P)} | compartments {len(BC)} | H {H}')
