"""Supplementary Fig. 8 - all 32 populations across the four tissue contexts, patient level.

Fig. 3c-f shows the four whose paired paratumour-to-primary shift has the largest effect among
those surviving correction. This is the whole set, on the same axes and the same test, so the
populations that do NOT move are as visible as the ones that do.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *
from scipy import stats
from statsmodels.stats.multitest import multipletests
from state_annotation.population_layer import POP

COMPS = [('TNK', 'T/NK'), ('Myeloid', 'Myeloid'), ('B', 'B/plasma'), ('Stroma', 'Stroma'),
         ('Endothelial', 'Endothelial')]
PARENT = {'TNK': 'T/NK', 'Myeloid': 'myeloid', 'B': 'B/plasma', 'Stroma': 'stroma',
          'Endothelial': 'endothelium'}
S2P = {s: p for c in POP.values() for p, ss in c.items() for s in ss}
P2C = {p: c for c, v in POP.items() for p in v}
PLIST = [p for c, _ in COMPS for p in POP[c]]
TG = {'normal': 'Normal/benign', 'benign_nodule': 'Normal/benign', 'paratumor': 'Paratumour',
      'primary': 'Primary PTC', 'LN_met': 'LN metastasis'}
TORD = ['Normal/benign', 'Paratumour', 'Primary PTC', 'LN metastasis']
TSHORT = ['Normal/\nbenign', 'Para-\ntumour', 'Primary\nPTC', 'LN\nmet.']
TCOL = dict(zip(TORD, ['#7f8c8d', '#148f77', '#c0392b', '#8e44ad']))
MIN_CELLS = 50
# MAIN - the populations shown in Fig. 3c-f - is derived below by the rule figure_3_tme.py applies,
# not listed by hand, so it cannot go stale when that rule selects a different population.
N_PANEL = 4

O = load_cells()
O['pop'] = O.state.map(S2P); O['tg'] = O.tissue.map(TG)
PROP = {}
for c, _ in COMPS:
    A = O[(O.state_comp == c) & O.tg.notna()]
    n = A.groupby(['patient', 'tg'], observed=True).size(); n = n[n >= MIN_CELLS]
    PROP[c] = (A.groupby(['patient', 'tg', 'pop'], observed=True).size().unstack('pop', fill_value=0)
               .reindex(n.index, fill_value=0).div(n, axis=0))
rows = []
for p in PLIST:
    d = PROP[P2C[p]][p].unstack('tg')[['Paratumour', 'Primary PTC']].dropna()
    rows.append(dict(population=p, n_paired=len(d), p=stats.wilcoxon(d.iloc[:, 0], d.iloc[:, 1])[1],
                     log2FC=np.log2((d['Primary PTC'].mean() + 2e-3) / (d['Paratumour'].mean() + 2e-3))))
PAIR = pd.DataFrame(rows).set_index('population')
PAIR['FDR'] = multipletests(PAIR.p, method='fdr_bh')[1]

# The Fig. 3c-f selection, by the rule stated in that figure's legend and applied in figure_3_tme.py:
# of the populations surviving BH correction, the N_PANEL with the largest absolute log2 fold
# change, ties broken by p value then by name. The log2FC pseudocount (2e-3) and the tie-break must
# stay identical to figure_3_tme.py or the two figures will disagree about which panels Fig. 3 shows.
MAIN = (PAIR[PAIR.FDR < 0.05]
        .assign(absfc=lambda d: d.log2FC.abs())
        .sort_values(['absfc', 'p', 'population'], ascending=[False, True, True])
        .head(N_PANEL).index.tolist())
print('Fig. 3c-f populations, derived here: ' + ', '.join(f'{p} ({PAIR.log2FC[p]:+.2f})' for p in MAIN))

# Soft cross-check against Fig. 3's own Source Data when it has been written, so a divergence
# between the two scripts is caught at build time rather than in proof. Absence is not an error:
# the figures must be buildable in any order.
_f3 = f'{ROOT}/results/v3_figures/source_data/SourceData_Fig3.xlsx'
if os.path.exists(_f3):
    _got = set(pd.read_excel(_f3, sheet_name='Fig3c', skiprows=3).population.unique())
    assert _got == set(MAIN), f'Fig. 3c-f disagreement: Fig. 3 source data has {sorted(_got)}, this script derives {sorted(MAIN)}'
    print('cross-check vs SourceData_Fig3.xlsx: agree')

NC, PW, PH, GX, GY = 4, 42.0, 24.0, 3.5, 4.5
TOP = 4
H = TOP + ((len(PLIST) + NC - 1) // NC) * (PH + GY)
fig = newfig(H)
rng = np.random.default_rng(0)
out = []
for i, pop in enumerate(PLIST):
    c = P2C[pop]
    x0, y0 = (i % NC) * (PW + GX), TOP + (i // NC) * (PH + GY)
    ax = ax_mm(fig, x0 + 12, y0 + 7, PW - 14, PH - 13)
    v_ = PROP[c][pop]
    vmax = max(float(v_.max()) * 1.08, 1e-3)
    # Only patients with both a paratumour and a primary sample enter the test; the rest are shown
    # but contribute nothing to it, so they are drawn open and the tested ones filled.
    w = v_.unstack('tg')[['Paratumour', 'Primary PTC']].dropna()
    tested = set(w.index)
    for j, t in enumerate(TORD):
        d = v_[v_.index.get_level_values('tg') == t]
        if len(d):
            pat = d.index.get_level_values('patient')
            int_ = np.array([q in tested for q in pat]) & (t in ('Paratumour', 'Primary PTC'))
            jx = j + rng.uniform(-0.17, 0.17, len(d))
            ax.scatter(jx[int_], d.values[int_], s=2.6, c=TCOL[t], lw=0, alpha=0.85,
                       zorder=2, clip_on=False)
            ax.scatter(jx[~int_], d.values[~int_], s=2.6, facecolor='none', edgecolor=TCOL[t],
                       lw=0.35, alpha=0.85, zorder=2, clip_on=False)
            ax.plot([j - 0.3, j + 0.3], [d.mean()] * 2, color='k', lw=0.9, zorder=3)
        out += [dict(population=pop, parent_compartment=c, tissue=t, patient=q, proportion=float(x))
                for (q, _), x in d.items()]
    for _, r in w.iterrows():
        ax.plot([1, 2], [r['Paratumour'], r['Primary PTC']], color='#999999', lw=0.25, zorder=1)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(0, vmax)
    ax.set_xticks(range(4)); ax.set_xticklabels(TSHORT, fontsize=5.2, linespacing=0.95)
    ax.tick_params(axis='x', length=0, pad=1)
    ax.set_yticks([0, vmax]); ax.set_yticklabels(['0', f'{vmax:.0%}'], fontsize=6.5)
    ax.tick_params(axis='y', length=1.4, pad=1)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    r = PAIR.loc[pop]
    star = '  (Fig. 3)' if pop in MAIN else ('  *' if r.FDR < 0.05 else '')
    text_mm(fig, x0 + 12, y0 + 1.6, pop + star, ha='left', fontweight='bold', fontsize=7)
    text_mm(fig, x0 + 12, y0 + 4.8, f'n = {int(r.n_paired)} paired, '
            + (f'FDR = {r.FDR:.3f}' if r.FDR >= 1e-3 else 'FDR < 0.001'), ha='left', fontsize=6.3)
    text_mm(fig, x0 + 2.5, y0 + 7 + (PH - 13) / 2, f'% of {PARENT[c]}', ha='center', va='center',
            rotation=90, fontsize=6)
source('a', pd.DataFrame(out).merge(PAIR.reset_index(), on='population'),
       'Share of its parent compartment held by each of the 32 populations, one point per patient '
       f'per tissue; a patient enters a tissue if it contributed >= {MIN_CELLS} cells of that '
       'compartment. Grey lines join the same patient\'s paratumour and primary samples; bars, '
       'group means. Each panel has its own y scale.')
save(fig, 'FigS8_population_abundance', sub='supp')
print('populations', len(PLIST), '| FDR<0.05', int((PAIR.FDR < 0.05).sum()), '| H', round(H))
