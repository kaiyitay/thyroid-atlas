"""Fig. 3 - remodelling of the thyroid tumour microenvironment across disease contexts.

The atlas's 87 TME states are grouped into 32 named populations by
scripts/state_annotation/population_layer.py. Nothing is merged away: the states appear at full
resolution in Supplementary Fig. 6. The compartment UMAPs, the full 87-state marker panel, the
remaining population comparisons and the external recovery analysis are all supplementary.

  a    canonical markers of the 32 populations, grouped by compartment
  b    where each population sits across four tissue contexts: share of its parent compartment, and
       enrichment relative to its share across all tissues
  c-f  of the populations whose paratumour-to-primary shift survives correction, the four with the
       largest absolute log2 fold change, patient-paired; the set is picked in code from PAIR, never
       listed by hand, and Supplementary Fig. 8 carries all 32 on the same axes
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *
from scipy import stats
from statsmodels.stats.multitest import multipletests
from state_annotation.population_layer import POP, MARKERS

COMPS = [('TNK', 'T/NK'), ('Myeloid', 'Myeloid'), ('B', 'B/plasma'), ('Stroma', 'Stroma'),
         ('Endothelial', 'Endothelial')]
PARENT = {'TNK': 'T/NK', 'Myeloid': 'myeloid', 'B': 'B/plasma', 'Stroma': 'stroma',
          'Endothelial': 'endothelium'}
S2P = {s: p for c in POP.values() for p, ss in c.items() for s in ss}
P2C = {p: c for c, v in POP.items() for p in v}
PLIST = [p for c, _ in COMPS for p in POP[c]]
GENES = list(dict.fromkeys(g for p in PLIST for g in MARKERS[p]))
CCOL = {'TNK': '#2e86c1', 'Myeloid': '#e67e22', 'B': '#7d3c98', 'Stroma': '#148f77',
        'Endothelial': '#c0392b'}

TG = {'normal': 'Normal/benign', 'benign_nodule': 'Normal/benign', 'paratumor': 'Paratumour',
      'primary': 'Primary PTC', 'LN_met': 'LN metastasis'}
TORD = ['Normal/benign', 'Paratumour', 'Primary PTC', 'LN metastasis']
TSHORT = ['Normal/\nbenign', 'Para-\ntumour', 'Primary\nPTC', 'LN\nmet.']
TCOL = dict(zip(TORD, ['#7f8c8d', '#148f77', '#c0392b', '#8e44ad']))
MIN_CELLS = 50                  # a patient enters a compartment's analysis at >= 50 of its cells

O = load_cells()
O['pop'] = O.state.map(S2P)
O['tg'] = O.tissue.map(TG)

# ---------------------------------------------------------------- patient-level proportions
# Each population as a share of its OWN parent compartment, one value per patient per tissue.
#
# The denominator n counts every cell of the compartment; k counts only cells in a named
# population. Every TME state now belongs to a population, so the two agree and the shares of a
# compartment sum to 1. They would not if a state were set aside, and the compartment is still
# the denominator in that case: dividing by the aggregated cells instead would raise every other
# population's abundance because one state was set aside, which is not a biological change.
PROP, NPAT = {}, {}
for c, _ in COMPS:
    A = O[(O.state_comp == c) & O.tg.notna()]
    n = A.groupby(['patient', 'tg'], observed=True).size()
    n = n[n >= MIN_CELLS]
    k = (A.groupby(['patient', 'tg', 'pop'], observed=True).size().unstack('pop', fill_value=0)
         .reindex(n.index, fill_value=0))
    PROP[c] = k.div(n, axis=0)
    NPAT[c] = {t: int((n.index.get_level_values('tg') == t).sum()) for t in TORD}

# paired paratumour -> primary PTC, same patient, Wilcoxon signed rank, BH across the 32 populations
rows = []
for p in PLIST:
    w = PROP[P2C[p]][p].unstack('tg')
    d = w[['Paratumour', 'Primary PTC']].dropna()
    st, pv = stats.wilcoxon(d['Paratumour'], d['Primary PTC']) if len(d) >= 6 else (np.nan, np.nan)
    rows.append(dict(population=p, compartment=P2C[p], n_paired=len(d), mean_paratumour=d['Paratumour'].mean(),
                     mean_primary=d['Primary PTC'].mean(), p=pv,
                     log2FC=np.log2((d['Primary PTC'].mean() + 2e-3) / (d['Paratumour'].mean() + 2e-3))))
PAIR = pd.DataFrame(rows).set_index('population')
assert PAIR.p.notna().all(), 'every population must be testable for the BH family to be all 32'
PAIR['FDR'] = multipletests(PAIR.p, method='fdr_bh')[1]   # BH family = all 32 populations

H = 215
fig = newfig(H)

# ================================================================ a: markers of the 32 populations
Y, RH, GP = 20, 4.0, 2.3
XG = 48
letter(fig, 'a', 0, 3)
MEAN = pd.read_csv(f'{ROOT}/results/v5_states/panel_mean_v3c.tsv', sep='\t', index_col=0)
FRAC = pd.read_csv(f'{ROOT}/results/v5_states/panel_frac_v3c.tsv', sep='\t', index_col=0)
NCELL = pd.read_csv(f'{ROOT}/results/v5_states/panel_n_v3c.tsv', sep='\t', index_col=0).cells
agg = lambda T: pd.DataFrame({p: T.loc[ss, GENES].mul(NCELL[ss], axis=0).sum() / max(NCELL[ss].sum(), 1)
                              for p, ss in [(p, pd.Index([s for s in S2P if S2P[s] == p])) for p in PLIST]}).T
pm, pf = agg(MEAN), agg(FRAC)
ax = ax_mm(fig, XG, Y, len(GENES) * GP, len(PLIST) * RH)
sc_ = dotplot(ax, pm, pf, GENES, PLIST, cmap='Reds', smax=20, zscore=True)
ax.xaxis.set_ticks_position('top')
ax.set_yticklabels(PLIST)
ax.tick_params(axis='y', length=0, pad=10)
b = 0
for c, lab in COMPS:
    n = len(POP[c])
    if b: ax.axhline(b - 0.5, color='#bbbbbb', lw=0.6)
    ax.add_patch(Rectangle((-1.9, b - 0.4), 0.8, n - 0.2, facecolor=CCOL[c], lw=0, clip_on=False))
    text_mm(fig, XG - 46.5, Y + (b + n / 2) * RH, lab, ha='center', va='center', rotation=90,
            fontsize=6.5, color=CCOL[c], fontweight='bold')
    b += n
source('a', dot_source(pm, pf, GENES, PLIST, 'population'),
       'Cell-weighted mean of the per-state mean log-normalised expression, and the matching '
            'fraction of cells expressing, for canonical markers of each population; colour is scaled to '
            'the highest population for each gene. Each population groups one or more cellular states.')

# ================================================================ b: tissue context
XH = XG + len(GENES) * GP + 7
letter(fig, 'b', XH - 5, 0)
AB = pd.DataFrame(index=PLIST, columns=TORD, dtype=float)
EN = pd.DataFrame(index=PLIST, columns=TORD, dtype=float)
for c, _ in COMPS:
    pr = PROP[c]
    mt = pr.groupby(level='tg').mean().reindex(TORD)
    overall = pr.mean()
    for p in POP[c]:
        AB.loc[p] = mt[p].values
        EN.loc[p] = np.log2((mt[p].values + 2e-3) / (overall[p] + 2e-3))
v = 2.0
axh = ax_mm(fig, XH, Y, len(TORD) * 5.4, len(PLIST) * RH)
xx, yy = np.meshgrid(range(len(TORD)), range(len(PLIST)))
imh = axh.scatter(xx.ravel(), yy.ravel(), s=np.clip(AB.values.ravel().astype(float), 0, None) * 150 + 0.8,
                  c=EN.values.ravel().astype(float), cmap='RdBu_r', vmin=-v, vmax=v, lw=0.15,
                  edgecolor='#555555')
axh.set_xlim(-0.6, len(TORD) - 0.4); axh.set_ylim(len(PLIST) - 0.4, -0.6)
axh.set_yticks([]); axh.set_xticks(range(len(TORD)))
axh.set_xticklabels(TORD, fontsize=6.5, rotation=90)
axh.xaxis.set_ticks_position('top'); axh.tick_params(length=0, pad=1)
for sp in axh.spines.values(): sp.set_visible(False)
b = 0
for c, _ in COMPS:
    b += len(POP[c])
    if b < len(PLIST): axh.axhline(b - 0.5, color='#bbbbbb', lw=0.6)
source('b', AB.rename_axis('population').reset_index().melt('population', var_name='tissue', value_name='mean_share_of_compartment')
       .merge(EN.rename_axis('population').reset_index().melt('population', var_name='tissue', value_name='log2_enrichment'))
       .merge(PAIR.reset_index()[['population', 'compartment', 'n_paired', 'p', 'FDR', 'log2FC']], on='population'),
       'Dot area, the mean over patients of the share of the parent compartment the population holds '
            'in that tissue; colour, log2 of that share over the population’s share across all four '
            'tissues. Patients per tissue across the five compartments: 3-5 normal or benign, 17-28 '
            'paratumour, 39-61 primary, 7-12 nodal.')

# ================================================================ c-f: the shifts that survive correction
# Chosen by the rule the legend states and by nothing else: of the populations that survive BH
# correction, the four with the largest absolute log2 fold change. Ties are broken by p value and
# then by name, so the panel set is a function of the data and cannot drift from its description.
N_PANEL = 4
SEL = (PAIR[PAIR.FDR < 0.05]
       .assign(absfc=lambda d: d.log2FC.abs())
       .sort_values(['absfc', 'p', 'population'], ascending=[False, True, True])
       .head(N_PANEL).index.tolist())
print(f'Fig. 3c-f: {len(PAIR[PAIR.FDR < 0.05])} of {len(PAIR)} populations survive correction; '
      f'the {N_PANEL} largest are ' + ', '.join(f'{p} ({PAIR.log2FC[p]:+.2f})' for p in SEL))
FY, FW, FH = Y + len(PLIST) * RH + 35, 40.0, 30.0
rng = np.random.default_rng(0)
rows_f = []
for i, pop in enumerate(SEL):
    c = P2C[pop]
    gx = i * (FW + 4.5)
    letter(fig, 'cdef'[i], gx, FY - 8)
    ax = ax_mm(fig, gx + 12, FY, FW - 14, FH - 10)
    v_ = PROP[c][pop]
    vmax = max(float(v_.max()) * 1.08, 1e-3)
    for j, t in enumerate(TORD):
        d = v_[v_.index.get_level_values('tg') == t]
        ax.scatter(j + rng.uniform(-0.17, 0.17, len(d)), d.values, s=3.4, c=TCOL[t], lw=0, alpha=0.85,
                   zorder=2, clip_on=False)
        if len(d): ax.plot([j - 0.3, j + 0.3], [d.mean()] * 2, color='k', lw=1.0, zorder=3)
        rows_f += [dict(population=pop, parent_compartment=c, tissue=t, patient=p, proportion=float(x))
                   for (p, _), x in d.items()]
    w = v_.unstack('tg')[['Paratumour', 'Primary PTC']].dropna()
    for _, r in w.iterrows():
        ax.plot([1, 2], [r['Paratumour'], r['Primary PTC']], color='#999999', lw=0.3, zorder=1)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(0, vmax)
    ax.set_xticks(range(4)); ax.set_xticklabels(TSHORT, fontsize=5.8, linespacing=0.95)
    ax.tick_params(axis='x', length=0, pad=1)
    ax.set_yticks([0, vmax]); ax.set_yticklabels(['0', f'{vmax:.0%}'])
    ax.tick_params(axis='y', length=1.4, pad=1)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    r = PAIR.loc[pop]
    text_mm(fig, gx + 12, FY - 4.6, pop, ha='left', fontweight='bold', fontsize=7.5)
    text_mm(fig, gx + 12, FY - 1.4, f'paired n = {int(r.n_paired)}, FDR = {r.FDR:.3f}', ha='left', fontsize=6.5)
    text_mm(fig, gx + 2.5, FY + (FH - 10) / 2, f'% of {PARENT[c]}', ha='center', va='center',
            rotation=90, fontsize=6.5)
source('c', pd.DataFrame(rows_f).merge(PAIR.reset_index()[['population', 'n_paired', 'p', 'FDR', 'log2FC']],
                                       on='population'),
       'Share of its parent compartment held by each population, one point per patient per tissue; '
       f'a patient enters a tissue if it contributed >= {MIN_CELLS} cells of that compartment. Grey '
       'lines join the same patient\'s paratumour and primary samples; bars, group means. These are '
       'the four largest absolute log2 fold changes among the '
       f'{int((PAIR.FDR < 0.05).sum())} populations whose paired paratumour-to-primary change survives '
       'BH correction across all 32.')

# ---- legends, in the free column under the population names
# ---- four keys on one baseline, titles aligned at YL, graphics at YL + 5
YL, LX = Y + len(PLIST) * RH + 8, [0, 45, 91, 136]
def size_key(x, sizes, labels, title):
    text_mm(fig, x, YL, title, fontsize=6.5)
    a = ax_mm(fig, x, YL + 4, 26, 5); a.axis('off')
    a.set_xlim(-0.5, len(sizes) - 0.5); a.set_ylim(-1, 1)
    for i, (sz, lb) in enumerate(zip(sizes, labels)):
        a.scatter(i, 0.35, s=sz, c='#9a9a9a', lw=0.15, edgecolor='#555555')
        a.text(i, -1.5, lb, ha='center', va='top', fontsize=6.5)
size_key(LX[0], [f * 20 for f in (0.25, 0.5, 0.75, 1.0)], ['25', '50', '75', '100'],
         'a  cells expressing (%)')
text_mm(fig, LX[1], YL, 'a  scaled mean expression', fontsize=6.5)
cbar(fig, sc_, LX[1], YL + 4.3, 26, 2.2, label=None, ticks=[0, 1])
size_key(LX[2], [f * 150 + 0.8 for f in (0.05, 0.2, 0.5)], ['5', '20', '50'],
         'b  share of parent compartment (%)')
text_mm(fig, LX[3], YL, 'b  enrichment vs all tissues (log$_2$)', fontsize=6.5)
cbar(fig, imh, LX[3], YL + 4.3, 30, 2.2, label=None, ticks=[-v, 0, v])
save(fig, 'Fig3_tme_states')
PAIR.to_csv(f'{ROOT}/results/v5_states/table_population_paired_shift.tsv', sep='\t')
print('populations', len(PLIST), '| genes', len(GENES), '| FDR < 0.05:',
      sorted(PAIR.index[PAIR.FDR < 0.05]), '| H', H)
