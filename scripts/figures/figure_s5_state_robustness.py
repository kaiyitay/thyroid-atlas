"""Supplementary Fig. 5 - recurrence and validation of the 16 malignant states, and how they relate to
published malignant programmes.

These are robustness metrics rather than biology; Fig. 2 carries the biological characterisation.
  a  recurrence and validation per state
  b  best-matching pan-cancer meta-programme (Gavish et al. 2023) per state

The malignant phenotypes Pu et al. 2021 describe in PTC are not scored as a panel here: two of the
four columns would be marker panels assembled for this work rather than gene sets that paper
reports, and panel b already compares the states with published meta-programmes. That table is
still written by malignant_state_characterisation.py.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *

V5 = f'{ROOT}/results/v5_states'
TS = pd.read_csv(f'{ROOT}/results/v3_states/table_states_Malignant.tsv', sep='\t', index_col=0)
VA = pd.read_csv(f'{ROOT}/results/v3_malignant/validation/table_malignant_validation.tsv', sep='\t', index_col=0)
ANN = json.load(open(f'{V5}/state_annotation.json'))
GAV = pd.read_csv(f'{V5}/table_state_vs_gavish.tsv', sep='\t').set_index('state')
mk = json.load(open(f'{ROOT}/results/v3_states/state_markers_v2.json'))

A = ANN['states']
# ordered by state number and coloured per state, as Fig. 2 is: the seven manually curated families
# that ordered and coloured these rows were withdrawn on 26 Dec 2026
rob = TS[TS.tier.isin(['robust', 'provisional'])].index.tolist()
rob = sorted(rob, key=lambda s: int(s.split('_')[-1]))
num_ = lambda s: s.split('_')[-1]
LAB = {s: f"M{num_(s)}  {A[s]['short']}" for s in rob}
fcol = {s: c for s, c in zip(rob, [plt.get_cmap('tab20')(i / 20) for i in range(len(rob))])}

H = 188   # trimmed when the former panel c was removed
fig = newfig(H)
RH = 4.4
XL = 44


def state_axis(ax, labels=True, pad=9):
    # labels=True gives the full name, 'short' the M-number alone: panel c sits far from panel b, so
    # it carries the short form rather than leaving the reader to assume the rows line up.
    ax.set_yticks(range(len(rob))); ax.set_ylim(len(rob) - 0.5, -0.5)
    if labels:
        ax.set_yticklabels([LAB[s] if labels is True else f'M{num_(s)}' for s in rob])
        ax.tick_params(axis='y', length=0, pad=pad)
        if labels is True:
            for i, s in enumerate(rob):
                ax.scatter(-0.012, i, transform=ax.get_yaxis_transform(), marker='s', s=14, c=[fcol[s]], lw=0, clip_on=False)
    else:
        ax.set_yticklabels([]); ax.tick_params(axis='y', length=0)


# ================================================================ a: recurrence and validation
letter(fig, 'a', 1, 0)
R = TS.loc[rob]; V = VA.loc[rob]
cols = [('Patients', R.n_patients_ge20, 'bar', (0, R.n_patients_ge20.max() * 1.1)),
        ('Datasets', R.n_datasets_ge20, 'bar', (0, R.n_datasets_ge20.max() * 1.1)),
        ('Held-out datasets\nrecovered (fraction)', R.datasets_replicated / R.datasets_tested, 'frac', (0, 1.05)),
        ('CNV-supported\nmalignant cells,\nAUROC', V.CNV_only_best_AUROC, 'dot', (0.5, 1.0)),
        ('vs non-malignant\nthyrocytes,\nAUROC', V.AUROC_state_vs_nonmalignant_thyrocytes, 'dot', (0.4, 1.0))]
cw, gap = 20, 6   # 6 mm so the 'Held-out datasets recovered (fraction)' header clears the next column
for k, (head, v, kind, lim) in enumerate(cols):
    ax = ax_mm(fig, XL + k * (cw + gap), 12, cw, len(rob) * RH)
    state_axis(ax, labels=(k == 0))
    text_mm(fig, XL + k * (cw + gap), 2, head, ha='left', linespacing=1.0, va='top')
    y = np.arange(len(rob))
    if kind in ('bar', 'frac'):
        ax.barh(y, v.values, height=0.7, color='#7f7f7f', lw=0)
        if kind == 'frac':
            for i, s in enumerate(rob):
                ax.text(1.0, i, f'{int(R.datasets_replicated[s])}/{int(R.datasets_tested[s])}', ha='right',
                        va='center', transform=ax.get_yaxis_transform(), fontsize=FS)
            ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(['0', '', '1'])
            ax.set_xlim(0, 1.6); ax.spines['bottom'].set_bounds(0, 1)
        else:
            ax.set_xlim(*lim)
    else:
        ok = v.values >= 0.8
        ax.axvline(0.8, color='k', lw=0.5, ls=(0, (2, 2)))
        for i in range(len(rob)):
            ax.plot([lim[0], v.values[i]], [i, i], color='#bfbfbf', lw=0.6, zorder=1)
        ax.scatter(v.values, y, s=16, c=np.where(ok, 'k', 'w'), edgecolor='k', lw=0.6, zorder=3, clip_on=False)
        ax.set_xlim(*lim); ax.set_xticks([lim[0], 0.8, 1.0]); ax.set_xticklabels([f'{lim[0]:g}', '0.8', '1'])
    ax.spines['left'].set_visible(k == 0); ax.tick_params(axis='x', pad=1)
source('a', R[['n_patients_ge20', 'n_datasets_ge20', 'datasets_tested', 'datasets_replicated']].join(
    V[['CNV_only_best_AUROC', 'CNV_only_recovered', 'AUROC_state_vs_nonmalignant_thyrocytes', 'cnv_share']]
    ).assign(state_label=[LAB[s] for s in rob]).rename_axis('state').reset_index(),
       'Per state: patients and datasets with >= 20 cells; held-out datasets in which the signature was '
       'recovered (AUROC >= 0.8) of those tested; best AUROC among clusters of re-clustered CNV-supported '
       'malignant cells; AUROC of the signature for the state vs non-malignant thyrocytes.')

# ================================================================ b: best-matching Gavish pan-cancer MP
Y1 = 12 + len(rob) * RH + 20
letter(fig, 'b', 1, Y1 - 6)
ax = ax_mm(fig, XL, Y1, 34, len(rob) * RH)
g = GAV.loc[rob]
ax.barh(range(len(rob)), g.r.values, height=0.7, color='#7f7f7f', lw=0)
state_axis(ax)
ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1])
ax.set_xlabel('Correlation with best-matching\npan-cancer meta-programme\n(Gavish et al.)', linespacing=1.0)
clean(ax)
for i, s in enumerate(rob):
    ax.text(1.03, i, f"{g.best_by_correlation[s]}", transform=ax.get_yaxis_transform(), va='center', ha='left')
source('b', g.assign(state_label=[LAB[s] for s in rob]).rename_axis('state').reset_index(),
       'For each state, the pan-cancer malignant meta-programme of Gavish et al. 2023 whose score across '
       'patient x state pseudobulk profiles correlates best with the state signature score, and the '
       'meta-programme sharing the most genes with the 25-gene state signature.')

save(fig, 'FigS5_state_robustness', sub='supp')
print('states', len(rob))
