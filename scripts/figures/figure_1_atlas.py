"""Fig. 1 - A harmonised single-cell atlas of thyroid cancer.

Panel letters follow reading order: a study design, b compartment UMAP, c dataset UMAP,
d dataset composition, e composition by tissue, f canonical markers.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *
from matplotlib.patches import FancyBboxPatch, Circle, Patch

O = load_cells()
DOT = pd.read_parquet(f'{DATA}/dot_compartment.parquet')

# Every number the schematic in panel a quotes is read from the analysis it describes rather than
# written here: the state hierarchy from the frozen tier table and the population mapping, and each
# cohort size from the table of the analysis that defines that cohort's patient set.
from state_annotation.population_layer import POP
ROB = TIERS[TIERS.tier == 'robust'].index
N_STATE = len(ROB)
N_MAL = sum(s.startswith('Malignant') for s in ROB)
N_TME = N_STATE - N_MAL
N_POP = sum(len(v) for v in POP.values())
_flow = pd.read_csv(f'{ROOT}/results/v4_nodal/table_patient_flow.tsv', sep='\t')
N_TCGA = int(_flow.loc[_flow.step == 'with a primary-tumour expression profile', 'n'].iloc[0])
_rep = pd.read_csv(f'{ROOT}/results/v4_replication/table_harmonised_summary.tsv',
                   sep='\t').set_index('cohort').n
N_REP = sorted(int(_rep[c]) for c in ('GSE153659', 'GSE60542'))
N_FNA = len(pd.read_csv(f'{ROOT}/results/v3_fna/retention/fna_technical_axis.tsv',
                        sep='\t', index_col=0))
# Ten compartments. The UMAP (b) and the marker dot plot (f) show all ten as single populations: the
# malignant / non-malignant split of the thyrocytes is an inferred, post-hoc assignment, not a clustering
# result, and it is introduced where it is justified (Fig. 2a). Panel e keeps the split, drawn as two
# shades of the one thyrocyte colour, because composition is the place it carries information.
CO = ['Malignant thyrocyte', 'Non-malignant thyrocyte', 'T/NK', 'B', 'Plasma', 'Myeloid', 'Mast', 'pDC', 'Fibroblast',
      'Pericyte/SMC', 'Endothelial']
CO_B = ['Thyrocyte'] + CO[2:]                  # ten compartments as plotted in b
N_CELL_TYPES = len(CO_B)
GREY_COMPS = ['Unresolved', 'Low-quality']
n_cells, n_samp, n_pat, n_ds = len(O), O['sample'].nunique(), O.patient.nunique(), O.dataset.nunique()
pct_grey = 100 * O.comp2.isin(GREY_COMPS).mean()
print(n_cells, n_samp, n_pat, n_ds, f'grey {pct_grey:.1f}%')
# A random subsample would leave the rare compartments all but invisible: mast is 828 cells (0.14% of
# the atlas) and would contribute ~300 points. Every cell of a compartment with < 5,000 cells is kept.
RARE_N = 5000
n_comp = O.comp1.value_counts()
RARE = [c for c in CO_B if n_comp.get(c, 0) < RARE_N]
sub = O.sample(n=min(220000, len(O)), random_state=0)
sub = pd.concat([sub, O[O.comp1.isin(RARE) & ~O.index.isin(sub.index)]])
print('rare compartments plotted in full:', {c: int(n_comp[c]) for c in RARE})

# dataset order (largest first) and colours: shared by panels c and d and by Supplementary Figs 1-2
ct = O.groupby(['dataset', 'tissue']).size().unstack(fill_value=0)
DS = ct.sum(1).sort_values(ascending=False).index.tolist()
json.dump(DS, open(f'{DATA}/dataset_order.json', 'w'))
dcol = dict(zip(sorted(DS), many_colors(len(DS))))

H = 234
fig = newfig(H)

# ================================================================ a: study design
# The atlas and its states are the trunk; the bulk and aspirate analyses are parallel applications of
# the same signatures, so the arrow after the states forks rather than continuing in series.
#
# The states step is drawn as the hierarchy the rest of the paper is read at, because the three
# numbers (103, the 16/87 split, and the 32 populations the 87 group into) are referred to
# throughout and were otherwise only recoverable from the Methods. It previously carried
# "87/103 recovered externally", which was the lenient recovery count (some external cluster matched
# the state) and so did not agree with the 43 specifically recovered states reported everywhere
# else; external recovery is a result, not part of the design, and is in Fig. 3f and Supp. Fig. 9.
#
# Panel a is width-critical: the five elements together need almost the full 172 mm, and the widest
# single label ("Two cohorts, n = 24 and 28", 34.1 mm at 8 pt) is wider than any box. Every x here
# is therefore derived from the measured width of the text it has to hold rather than set by eye,
# and the assertion at the end fails the build if anything would run outside the axes.
letter(fig, 'a', 1, 0)
ax = ax_mm(fig, 5, 1, 172, 34); ax.axis('off'); ax.set_xlim(0, 172); ax.set_ylim(0, 34)
fig.canvas.draw()
_rend = fig.canvas.get_renderer()
def tw(t, bold=False):
    """Rendered width of a label in mm."""
    o = fig.text(0, 0, t, fontsize=FS, fontweight='bold' if bold else 'normal')
    w = o.get_window_extent(_rend).width / fig.dpi * 25.4
    o.remove()
    return w

heads = ['Public scRNA-seq', 'Harmonised atlas']
lines = [[f'{n_ds} datasets, {n_pat} patients', f'{n_samp} samples'],
         [f'{n_cells:,} cells', f'{N_CELL_TYPES} compartments']]
PAD, GAP, AG = 2.1, 1.6, 3.5          # box padding, gap between columns, clear space for an arrow
half = [max([tw(h, True)] + [tw(l) for l in ls]) / 2 for h, ls in zip(heads, lines)]
xs = [half[0], 0.0]
xs[1] = xs[0] + half[0] + AG + half[1]
yi = 24
# 1 datasets: stacked sheets
for k in range(3):
    ax.add_patch(FancyBboxPatch((xs[0] - 5 + k * 1.4, yi - 4 + k * 1.4), 8, 6, boxstyle='round,pad=0,rounding_size=0.8',
                                fc=['#d6eaf8', '#aed6f1', '#5dade2'][k], ec='k', lw=0.5))
# 2 atlas: miniature of the real embedding
mini = sub.sample(6000, random_state=1)
ux = (mini.umap_1 - mini.umap_1.min()) / (mini.umap_1.max() - mini.umap_1.min())
uy = (mini.umap_2 - mini.umap_2.min()) / (mini.umap_2.max() - mini.umap_2.min())
ax.scatter(xs[1] - 6 + ux * 12, yi - 5.5 + uy * 11, s=0.25, lw=0,
           c=mini.comp2.map(COMP_COL).fillna('#cccccc').tolist(), rasterized=True)
for x, h, (l1, l2) in zip(xs, heads, lines):
    ax.text(x, 16, h, ha='center', va='top', fontweight='bold')
    ax.text(x, 12, l1, ha='center', va='top')
    ax.text(x, 8, l2, ha='center', va='top', color=GREY_TXT)
ax.annotate('', xy=(xs[1] - half[1], yi), xytext=(xs[0] + half[0], yi),
            arrowprops=dict(arrowstyle='-|>', lw=0.7, color='k', mutation_scale=7))

# 3 states: the hierarchy, as boxes. The states split into malignant and microenvironmental, and
# the microenvironmental ones group into the populations the figures from Fig. 3 onward speak in.
EC, FCH = '#b8b8b8', '#f0f0f0'
LLAB, RLAB = 'Malignant states', ('TME states', 'TME populations')
BX0 = xs[1] + half[1] + AG
BL = (BX0, BX0 + tw(LLAB) + 2 * PAD)
BR = (BL[1] + GAP, BL[1] + GAP + max(tw(t) for t in RLAB) + 2 * PAD)
BXE = BR[1]
ax.annotate('', xy=(BX0, 20.4), xytext=(xs[1] + half[1], 20.4),
            arrowprops=dict(arrowstyle='-|>', lw=0.7, color='k', mutation_scale=7))
def hbox(x0, x1, y0, y1, fc='w'):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.9',
                                fc=fc, ec=EC, lw=0.5, zorder=1))
def nbox(x0, x1, y0, y1, n, lab):
    """Box with a large count over its label, centred in the box."""
    hbox(x0, x1, y0, y1)
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    ax.text(xm, ym + 2.6, n, ha='center', va='center', fontsize=10, fontweight='bold', zorder=2)
    ax.text(xm, ym - 1.6, lab, ha='center', va='center', fontsize=FS, zorder=2)
HY, YTOP, YMID1, YMID2, YBOT = 27.4, 25.4, 15.4, 12.6, 2.6
hbox(BX0, BXE, HY, HY + 4.8, fc=FCH)
ax.text((BX0 + BXE) / 2, HY + 2.4, f'{N_STATE} cellular states', ha='center', va='center',
        fontweight='bold', zorder=2)
XL, XR = sum(BL) / 2, sum(BR) / 2                   # connector from the header to the two columns
ax.plot([(BX0 + BXE) / 2] * 2, [HY - 1.3, HY], color=EC, lw=0.6, solid_capstyle='butt')
ax.plot([XL, XR], [HY - 1.3] * 2, color=EC, lw=0.6, solid_capstyle='butt')
for xc in (XL, XR):
    ax.plot([xc] * 2, [YTOP, HY - 1.3], color=EC, lw=0.6, solid_capstyle='butt')
nbox(*BL, YBOT, YTOP, str(N_MAL), LLAB)
nbox(*BR, YMID1, YTOP, str(N_TME), RLAB[0])
ax.annotate('', xy=(XR, YMID2), xytext=(XR, YMID1),
            arrowprops=dict(arrowstyle='-|>', lw=0.6, color=EC, mutation_scale=6))
nbox(*BR, YBOT, YMID2, str(N_POP), RLAB[1])

# fork: the two applications run in parallel off the frozen states
YU, YL = 28.5, 10.5
XF = BXE + AG
ax.plot([BXE, XF], [20.4, 20.4], color='k', lw=0.7, solid_capstyle='butt')
ax.plot([XF, XF], [YL, YU], color='k', lw=0.7, solid_capstyle='butt')
for yb in (YU, YL):
    ax.annotate('', xy=(XF + 5.5, yb), xytext=(XF, yb),
                arrowprops=dict(arrowstyle='-|>', lw=0.7, color='k', mutation_scale=7))
# 4 bulk tumours: tube + mini heatmap
r3 = np.random.default_rng(4)
ax.add_patch(FancyBboxPatch((XF + 7, YU - 4.6), 11, 9.2, boxstyle='round,pad=0,rounding_size=1', fc='w', ec='k', lw=0.5))
hm = r3.normal(size=(4, 6))
for i in range(4):
    for j in range(6):
        ax.add_patch(Rectangle((XF + 7.8 + j * 1.56, YU - 3.7 + i * 1.85), 1.5, 1.75,
                               fc=plt.get_cmap('RdBu_r')(0.5 + hm[i, j] / 5), lw=0))
# 5 aspirates: nodule, needle and syringe
ax.add_patch(Circle((XF + 8.2, YL), 1.4, fc='#f5b7b1', ec='k', lw=0.5))
ax.plot([XF + 9.6, XF + 12.4], [YL, YL], color='k', lw=0.8)
ax.add_patch(Rectangle((XF + 12.4, YL - 1.3), 5.2, 2.6, fc='#eaf2f8', ec='k', lw=0.5))
ax.add_patch(Rectangle((XF + 17.6, YL - 2.2), 0.8, 4.4, fc='k', lw=0))
APP = [(YU, 'Bulk tumours', f'TCGA-THCA, n = {N_TCGA}',
        f'Two cohorts, n = {N_REP[0]} and {N_REP[1]}'),
       (YL, 'Aspirates (FNA)', f'Bulk FNA, n = {N_FNA}', 'Single-cell FNA')]
XA = XF + 20
for yb, h, l1, l2 in APP:
    ax.text(XA, yb + 4.2, h, ha='left', va='top', fontweight='bold')
    ax.text(XA, yb + 0.6, l1, ha='left', va='top')
    ax.text(XA, yb - 3.0, l2, ha='left', va='top', color=GREY_TXT)
_right = XA + max([tw(h, True) for _, h, _, _ in APP] + [tw(l) for _, _, l1, l2 in APP for l in (l1, l2)])
assert xs[0] - half[0] >= -0.5 and _right <= 172.5, \
    f'panel a overflows the axes: left {xs[0] - half[0]:.1f}, right {_right:.1f} of 172'
HIER = [(f'{N_STATE} cellular states', ''), (str(N_MAL), LLAB), (str(N_TME), RLAB[0]),
        (str(N_POP), RLAB[1])]
source('a', pd.DataFrame([dict(step=h, line1=l1, line2=l2) for h, (l1, l2) in zip(heads, lines)]
                         + [dict(step='Cell states', line1=n, line2=lab) for n, lab in HIER]
                         + [dict(step=h, line1=l1, line2=l2) for _, h, l1, l2 in APP]),
       'Text of each step of the study-design schematic; every count is computed, not written in '
       'the figure script.')

# ================================================================ b, c: UMAPs (equal size, aligned)
Y0, UH = 38, 70
for k, (lt, x0) in enumerate((('b', 1), ('c', 93))):
    letter(fig, lt, x0, Y0)
    ax = ax_mm(fig, x0 + 3, Y0 + 2, 84, UH)
    if k == 0:
        # rare compartments drawn last and a little larger, so they are not buried under myeloid
        perm = np.random.default_rng(0).permutation(len(sub))
        nper = sub.comp1.map(n_comp).fillna(0).values
        bc_order = perm[np.argsort(-nper[perm], kind='stable')]
        psize = np.where(sub.comp1.isin(RARE).values, 0.5, 0.12)
        umap_ax(ax, sub.umap_1, sub.umap_2, sub.comp1.map(COMP_COL).fillna('#d9d9d9'), s=psize, order=bc_order)
        cen = O[O.comp1.isin(CO_B)].groupby('comp1')[['umap_1', 'umap_2']].median()
        from adjustText import adjust_text
        nm = {'Pericyte/SMC': 'Pericyte/\nSMC'}
        tx = [ax.text(r.umap_1, r.umap_2, nm.get(c, c), ha='center', va='center', linespacing=0.95)
              for c, r in cen.iterrows()]
        adjust_text(tx, ax=ax, expand=(1.05, 1.15), only_move={'text': 'xy'})
        umap_arrows(ax)
    else:
        umap_ax(ax, sub.umap_1, sub.umap_2, sub.dataset.map(dcol), s=0.12)
source('b-c', sub[['umap_1', 'umap_2', 'comp1', 'comp2', 'dataset']]
       .rename(columns={'comp1': 'compartment', 'comp2': 'population_with_inferred_thyrocyte_split'})
       .rename_axis('cell').reset_index(),
       f'UMAP coordinates of the {len(sub):,} cells plotted (of {n_cells:,}): a random 220,000 plus every '
       f'cell of the compartments holding fewer than {RARE_N:,} ({", ".join(RARE)}). Colour is '
       f'compartment (b) or dataset (c), over {N_CELL_TYPES} compartments. The inferred malignant / '
       f'non-malignant thyrocyte assignment is given for reference.')

# ================================================================ d: dataset composition
Y1 = 113
letter(fig, 'd', 1, Y1)
ctb = ct.loc[DS]
tis = [t for t in TISSUE_COL if t in ctb.columns]
nr = len(ctb); rowh = 3.3
ax = ax_mm(fig, 28, Y1 + 6, 32, nr * rowh)
left = np.zeros(nr)
for t in tis:
    ax.barh(range(nr), ctb[t] / 1000, left=left, color=TISSUE_COL[t], height=0.78, lw=0)
    left += ctb[t].values / 1000
ax.set_yticks(range(nr)); ax.set_yticklabels(DS); ax.set_ylim(nr - 0.5, -0.5)
ax.tick_params(axis='y', length=0, pad=10)
for i, d in enumerate(DS):
    ax.scatter(-0.075, i, transform=ax.get_yaxis_transform(), marker='s', s=14, c=[dcol[d]], lw=0, clip_on=False)
ax.set_xlabel('Cells (thousands)')
npat = O.groupby('dataset').patient.nunique(); nsam = O.groupby('dataset')['sample'].nunique()
cond = O.groupby('dataset').condition.agg(lambda s: '+'.join(sorted({c for c in s.unique() if c in ('PTC', 'ATC')})))
for xm, head, vals, ha in ((67, 'Samples', nsam, 'right'), (79, 'Patients', npat, 'right'), (81.5, 'Type', cond, 'left')):
    text_mm(fig, xm, Y1 + 1.8, head, ha=ha)
    for i, d in enumerate(DS):
        text_mm(fig, xm, Y1 + 6 + (i + 0.5) * rowh, str(vals[d]), ha=ha, va='center')
ax_l = ax_mm(fig, 3, Y1 + 6 + nr * rowh + 9, 86, 8); ax_l.axis('off')
ax_l.legend(handles=[Line2D([], [], marker='s', ls='', mfc=TISSUE_COL[t], mec='none', ms=5, label=TISSUE_LAB[t]) for t in tis],
            loc='upper left', ncol=3, columnspacing=0.8, handletextpad=0.2, borderaxespad=0)
source('d', ctb.assign(samples=nsam.reindex(DS), patients=npat.reindex(DS), cancer_types=cond.reindex(DS))
       .rename_axis('dataset').reset_index(),
       'Cells per dataset (rows) and tissue type (columns), with samples, patients and cancer types; '
       'dataset colour key shared with c.')

# ================================================================ e: composition by tissue (sample level)
# Primary tumours are split by histology: papillary and anaplastic carcinoma differ enough in
# composition that a pooled mean over both describes neither. Compartments, not the inferred
# malignant / non-malignant thyrocyte split: that assignment is made in Fig. 2a, and composition by
# malignancy call belongs there.
letter(fig, 'e', 93, Y1)
cc = O[O.comp1.isin(CO_B)]
ps = pd.crosstab(cc['sample'], cc.comp1)
ps = ps[ps.sum(1) >= 100]
pf = ps.div(ps.sum(1), axis=0)
smeta = cc.groupby('sample')[['tissue', 'condition']].first().reindex(pf.index)
ROWS = [('primary', 'PTC', 'Primary tumour, PTC'), ('primary', 'ATC', 'Primary tumour, ATC'),
        ('LN_met', None, 'LN metastasis'), ('LN_met_recurrent', None, 'Recurrent LN metastasis'),
        ('distant_met', None, 'Distant metastasis'), ('paratumor', None, 'Paratumour'),
        ('normal', None, 'Normal thyroid'), ('benign_nodule', None, 'Benign nodule')]
sel = {}
for t, cnd, lab in ROWS:
    m = smeta.tissue == t
    if cnd is not None:
        m &= smeta.condition == cnd
    if m.sum():
        sel[lab] = pf.index[m]
labs = [lab for _, _, lab in ROWS if lab in sel]
ft = pd.DataFrame({lab: pf.loc[sel[lab], [c for c in CO_B if c in pf.columns]].mean() for lab in labs}).T
nsm = pd.Series({lab: len(sel[lab]) for lab in labs})
MIN_N = 3
rowf = 4.6
ax = ax_mm(fig, 128, Y1 + 6, 34, len(ft) * rowf)
left = np.zeros(len(ft))
for c in ft.columns:
    ax.barh(range(len(ft)), ft[c], left=left, color=COMP_COL[c], height=0.78, lw=0)
    left += ft[c].values
for i, lab in enumerate(labs):
    if nsm[lab] < MIN_N:
        ax.barh(i, 1, color='none', hatch='////', edgecolor='w', height=0.78, lw=0)
ax.set_yticks(range(len(ft))); ax.set_yticklabels(labs); ax.set_ylim(len(ft) - 0.5, -0.5)
ax.tick_params(axis='y', length=0)
ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(['0', '0.5', '1'])
ax.set_xlabel('Mean fraction of cells per sample')
text_mm(fig, 178, Y1 + 1.8, 'Samples', ha='right')
for i, lab in enumerate(labs):
    text_mm(fig, 174, Y1 + 6 + (i + 0.5) * rowf, str(nsm[lab]), ha='right', va='center')
ax_l = ax_mm(fig, 95, Y1 + 6 + len(ft) * rowf + 10, 84, 14); ax_l.axis('off')
hd = [Line2D([], [], marker='s', ls='', mfc=COMP_COL[c], mec='none', ms=5,
             label=COMP_SHORT.get(c, c)) for c in CO_B if c in ft.columns]
hd.append(Patch(facecolor='#c8c8c8', hatch='////', edgecolor='w', lw=0, label=f'< {MIN_N} samples'))
ax_l.legend(handles=hd, loc='upper left', ncol=4, columnspacing=0.8, handletextpad=0.2, borderaxespad=0)
source('e', ft.assign(n_samples=nsm).rename_axis('group').reset_index(),
       'Mean over samples (>= 100 resolved cells) of the fraction of cells in each compartment, per tissue '
       f'type, with primary tumours split by histology; n_samples per group. Groups with < {MIN_N} '
       'samples are hatched.')

# ================================================================ f: canonical markers
Y2 = 183
letter(fig, 'f', 1, Y2)
genes = ['TG', 'TPO', 'PAX8', 'KRT19', 'LGALS3', 'PTPRC', 'CD3D', 'NKG7', 'MS4A1', 'CD79A', 'MZB1', 'JCHAIN', 'CD68', 'LYZ',
         'CD14', 'TPSAB1', 'KIT', 'LILRA4', 'COL1A1', 'DCN', 'PDGFRA', 'RGS5', 'ACTA2', 'PECAM1', 'VWF', 'PLVAP']
grp = ['Thyrocyte', 'T/NK', 'B', 'Plasma', 'Myeloid', 'Mast', 'pDC', 'Fibroblast', 'Pericyte/SMC', 'Endothelial']
genes = [g for g in genes if g in DOT.columns]
ax = ax_mm(fig, 28, Y2 + 2, len(genes) * 4.25, len(grp) * 3.4)
sc_ = dotplot(ax, DOT.loc['mean'], DOT.loc['frac'], genes, grp, cmap='Reds', smax=26)
ax.tick_params(axis='y', pad=10)
for i, g in enumerate(grp):
    ax.scatter(-0.02, i, transform=ax.get_yaxis_transform(), marker='s', s=14,
               c=[COMP_COL.get(g, COMP_COL['Thyrocyte'])], lw=0, clip_on=False)
dot_legend(fig, sc_, 148, Y2 + 2, smax=26)
source('f', dot_source(DOT.loc['mean'], DOT.loc['frac'], genes, grp, 'compartment'),
       'Dot plot: per compartment and gene, mean log-normalised expression, min-max scaled value (colour) '
       'and fraction of cells expressing (size). Thyrocytes are pooled into one compartment here.')
save(fig, 'Fig1_atlas_overview')
