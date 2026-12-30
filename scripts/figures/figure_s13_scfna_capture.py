"""Supplementary Fig. 13 - capture of the atlas immune states in single-cell aspirates.

The two panels answer different questions:
  a  matches each atlas state to the FNA cluster it separates best. The match is made per state and
     is NOT exclusive, so several atlas states may pick the same cluster.
  b  partitions cells. Each cell is assigned to the one state whose z-scored signature scores
     highest in it, so every cell counts once and nothing is double counted.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *

SC = pd.read_csv(f'{ROOT}/results/v3_fna/scfna_capture/table_scfna_state_capture.tsv', sep='\t')
SC['cap'] = SC.captured.astype(str).eq('True')
LORD = ['T/NK', 'Myeloid', 'B', 'Plasma']
SC['_o'] = SC.lineage.map({l: i for i, l in enumerate(LORD)}).fillna(9)
SC = SC.sort_values(['_o', 'best_AUROC'], ascending=[True, False]).reset_index(drop=True)

H = 160
fig = newfig(H)

# ============================================================ a. capture per state
ax = ax_mm(fig, 16, 10, 160, 32)
letter(fig, 'a', 0, 5)
x = np.arange(len(SC))
col = [COMP_COL.get(l, '#555555') if c else '#d4d4d4' for l, c in zip(SC.lineage, SC.cap)]
ax.bar(x, SC.best_AUROC, color=col, lw=0, width=0.8)
ax.axhline(0.8, ls=(0, (3, 2)), lw=0.5, color='k')
ax.set_xticks(x)
ax.set_xticklabels([row_label(s) for s in SC.state], rotation=90, fontsize=4.2)
for t_, c_ in zip(ax.get_xticklabels(), SC.lineage):
    t_.set_color(COMP_COL.get(c_, 'k'))
ax.set_ylim(0.5, 1.02)
ax.set_xlim(-0.8, len(SC) - 0.2)
ax.set_ylabel('Best FNA-cluster AUROC')
# boundaries between lineages, so the grouping is readable without a title
for b_ in np.cumsum(SC.lineage.value_counts()[LORD].reindex(LORD).dropna().values)[:-1]:
    ax.axvline(b_ - 0.5, color='#c8c8c8', lw=0.4)
ncap = int(SC.cap.sum())
ax.legend(handles=[Line2D([], [], marker='s', ls='', ms=3.4, mfc='#555555', mec='none',
                          label=f'Captured, AUROC $\\geq$ 0.80 ({ncap} of {len(SC)}); '
                                'bar colour is the lineage'),
                   Line2D([], [], marker='s', ls='', ms=3.4, mfc='#d4d4d4', mec='none',
                          label=f'Not captured ({len(SC) - ncap})')],
          loc='lower left', bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=6.2,
          handletextpad=0.3, columnspacing=1.2)
clean(ax)
source('a', SC[['state', 'name', 'lineage', 'n_genes', 'best_AUROC', 'best_cluster_cells', 'cap']]
       .rename(columns={'cap': 'captured'}),
       'Each of the 59 atlas immune states against the cluster it separates best in the single-cell '
       'aspirate data, by signature AUROC. The best-matching cluster is chosen per state and is not '
       'exclusive, so several states may match the same cluster; best_cluster_cells gives its size.')

# ============================================================ b. abundance by condition
BY = 88   # panel a's longest rotated label reaches ~74 mm
d = SC[SC.cap].set_index('state')[['share_HT', 'share_IRAE', 'share_Normal']]
top = d.max(1).sort_values(ascending=False).index[:20]
ax = ax_mm(fig, 62, BY, 24, 20 * 2.6)
letter(fig, 'b', 0, BY - 6)
im = ax.imshow(d.loc[top].values * 100, cmap='Purples', aspect='auto', interpolation='nearest')
ax.set_xticks(range(3))
ax.set_xticklabels(['Hashimoto\nthyroiditis', 'irAE\nthyroiditis', 'Normal\nthyroid'],
                   rotation=90, fontsize=6.2)
ax.set_yticks(range(len(top)))
ax.set_yticklabels([row_label(s) for s in top], fontsize=5.4)
for t_, s_ in zip(ax.get_yticklabels(), top):
    t_.set_color(COMP_COL.get(SC.set_index('state').lineage[s_], 'k'))
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
cbar(fig, im, 92, BY + 2, 26, 2.2, label='Share of that lineage\u2019s cells (%)')
source('b', d.loc[top].reset_index(),
       'Share of each lineage\u2019s cells assigned to each captured state, by aspirate condition, under '
       'a winner-take-all assignment of every cell to its highest-scoring state. Top 20 captured '
       'states by maximum share. All conditions are non-malignant.')

save(fig, 'FigS13_scfna_capture', sub='supp')
print(f'states {len(SC)} | captured {ncap} | H {H}')
