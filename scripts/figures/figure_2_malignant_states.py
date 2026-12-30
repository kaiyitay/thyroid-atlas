"""Fig. 2 - How malignant thyrocytes are identified, and the recurrent programmes they resolve into.

Panel letters follow reading order:
  a  how a thyrocyte is called malignant, and how much copy-number support that call has
  b  UMAP of the 16 retained states, annotated biologically
  c  marker genes per state
  d  reference programme scores per state (patient-level pseudobulk)
  e  NMF meta-programmes, named, and their overlap with the state signatures
  f  state composition of primary tumours and nodal metastases
Robustness and recurrence metrics moved to Supplementary Fig. 4.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

V5 = f'{ROOT}/results/v5_states'
O = load_cells()
DOT = pd.read_parquet(f'{DATA}/dot_state.parquet')
TS = pd.read_csv(f'{ROOT}/results/v3_states/table_states_Malignant.tsv', sep='\t', index_col=0)
NM = json.load(open(f'{ROOT}/results/v3_fna/inputs/state_names.json'))
SS = json.load(open(f'{ROOT}/results/v3_fna/inputs/state_signatures.json'))
MPg = json.load(open(f'{ROOT}/results/v3_states/malignant_metaprogrammes.json'))
MPt = pd.read_csv(f'{ROOT}/results/v3_states/table_malignant_metaprogrammes.tsv', sep='\t', index_col=0)
mk = json.load(open(f'{ROOT}/results/v3_states/state_markers_v2.json'))
ANN = json.load(open(f'{V5}/state_annotation.json'))
PSC = pd.read_csv(f'{V5}/table_state_programme_scores.tsv', sep='\t')
CNVT = pd.read_csv(f'{V5}/table_thyrocyte_cnv_by_tissue.tsv', sep='\t', index_col=0)
CB = pd.read_csv(f'{ROOT}/results/v3_malignant/table_call_basis_by_tissue.tsv', sep='\t')
THR = pd.read_csv(f'{V5}/table_expression_thresholds.tsv', sep='\t', index_col=0).expr_threshold

rob = TS[TS.tier.isin(['robust', 'provisional'])].index.tolist()
M = O[O.state_comp == 'Malignant'].copy()
mps = MPt[MPt.n_patients >= 3].index.tolist()

# ---------------------------------------------------------------- one state order, by state number
# The seven manually curated families were withdrawn on 26 Dec 2026, so rows are ordered by state
# number and nothing in the ordering or the colouring can be read as a classification. Each state
# gets its own colour, which links a UMAP cluster to its row in c, e and f and says nothing more.
A = ANN['states']
rob = sorted(rob, key=lambda s: int(s.split('_')[-1]))
num_ = lambda s: s.split('_')[-1]
num = {s: num_(s) for s in rob}
# label: state number (so the id is never lost) + the state's top three signature genes, the same
# convention as the 87 TME states. Marker expression and reference-programme scores
# per state are in Supplementary Table S7c and in panels e and f.
LAB = {s: mal_name(s) for s in rob}      # shared with Fig. 7c through figure_style
fcol = {s: c for s, c in zip(rob, [plt.get_cmap('tab20')(i / 20) for i in range(len(rob))])}

H = 232
fig = newfig(H)
RH = 3.5                                   # shared row height (mm) for the state rows in c, d, e


def state_axis(ax, labels=True, pad=9, swatch_x=-0.012):
    ax.set_yticks(range(len(rob))); ax.set_ylim(len(rob) - 0.5, -0.5)
    if labels:
        ax.set_yticklabels([LAB[s] for s in rob]); ax.tick_params(axis='y', length=0, pad=pad)
        for i, s in enumerate(rob):
            ax.scatter(swatch_x, i, transform=ax.get_yaxis_transform(), marker='s', s=14, c=[fcol[s]], lw=0, clip_on=False)
    else:
        ax.set_yticklabels([]); ax.tick_params(axis='y', length=0)


# ================================================================ a: how thyrocytes are called malignant
letter(fig, 'a', 1, 0)
TH = O[O.compartment == 'Thyrocyte'].copy()
TH['mal'] = TH.malignant.astype(bool)
TH['cnvp'] = TH.cnv_pos.fillna(False).astype(bool)

# a1 - the two expression scores the call is based on
ax = ax_mm(fig, 8, 5, 42, 26)
sa = TH.sample(n=min(60000, len(TH)), random_state=0)
for lab, col, z in (('Non-malignant', COMP_COL['Non-malignant thyrocyte'], 1), ('Inferred malignant', COMP_COL['Malignant thyrocyte'], 2)):
    d = sa[sa.mal == (lab == 'Inferred malignant')]
    ax.scatter(d.TDS_score, d.PTC_score, s=0.12, c=col, lw=0, rasterized=True, zorder=z)
# the expression rule is a threshold on (PTC - TDS), so it is a diagonal here; one per dataset,
# each the 95th percentile of that difference among the dataset's own paratumour thyrocytes
xr = np.array([sa.TDS_score.min(), sa.TDS_score.max()])
ax.fill_between(xr, xr + THR.min(), xr + THR.max(), color='k', alpha=0.10, lw=0, zorder=3)
ax.plot(xr, xr + THR.median(), color='k', lw=0.7, ls=(0, (3, 2)), zorder=4)
ax.set_xlim(*xr); ax.set_ylim(sa.PTC_score.min(), sa.PTC_score.max())
ax.set_xlabel('Thyroid differentiation score'); ax.set_ylabel('PTC score')
clean(ax)
axk = ax_mm(fig, 4, 39, 72, 7); axk.axis('off')
axk.legend(handles=[Line2D([], [], marker='o', ls='', mfc=COMP_COL['Malignant thyrocyte'], mec='none', ms=3, label='Inferred malignant'),
                    Line2D([], [], marker='o', ls='', mfc=COMP_COL['Non-malignant thyrocyte'], mec='none', ms=3, label='Non-malignant'),
                    Line2D([], [], color='k', lw=0.7, ls=(0, (3, 2)), label='Expression threshold'),
                    Patch(facecolor='k', alpha=0.10, lw=0, label='Range across datasets')],
           loc='upper left', ncol=2, columnspacing=0.8, handletextpad=0.4, borderaxespad=0, handlelength=1.4)

# a2 - what each call actually rests on
BK = ['CNV + expression', 'CNV only', 'CNV (ATC, dedifferentiated)', 'expression only', 'metastasis site only']
BKL = ['CNV and expression', 'CNV only', 'CNV only (ATC)', 'Expression only', 'Metastasis site only']
BKC = ['#1a5276', '#2e86c1', '#5dade2', '#f1948a', '#d5d8dc']
cb = CB.groupby('tissue', observed=True)[BK].sum()
cb = cb[cb.sum(1) > 0]
TL = {'primary': 'Primary tumour', 'LN_met': 'LN metastasis', 'LN_met_recurrent': 'Recurrent LN met.',
      'distant_met': 'Distant metastasis'}
cb = cb.reindex([t for t in ['primary', 'LN_met', 'LN_met_recurrent', 'distant_met'] if t in cb.index])
cbf = cb.div(cb.sum(1), axis=0)
ax = ax_mm(fig, 76, 6, 36, 20)
left = np.zeros(len(cbf))
for k, c in zip(BK, BKC):
    ax.barh(range(len(cbf)), cbf[k], left=left, color=c, height=0.7, lw=0)
    left += cbf[k].values
ax.set_yticks(range(len(cbf))); ax.set_yticklabels([TL[i] for i in cbf.index]); ax.set_ylim(len(cbf) - 0.5, -0.5)
ax.tick_params(axis='y', length=0, pad=1)
ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(['0', '0.5', '1'])
ax.set_xlabel('Fraction of inferred malignant cells')
for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
axl = ax_mm(fig, 76, 34, 60, 10); axl.axis('off')
axl.legend(handles=[Patch(facecolor=c, lw=0, label=l) for l, c in zip(BKL, BKC)], loc='upper left',
           ncol=2, columnspacing=0.8, handletextpad=0.3, borderaxespad=0, handlelength=1.0)

# a3 - copy-number support, by how aneuploid the tissue is expected to be
ax = ax_mm(fig, 146, 6, 30, 20)
cv = CNVT.reindex([t for t in ['primary', 'LN_met', 'LN_met_recurrent', 'distant_met'] if t in CNVT.index])
ax.barh(range(len(cv)), cv.pct_cnv, color='#2e86c1', height=0.7, lw=0)
ax.set_yticks(range(len(cv))); ax.set_yticklabels([TL[i] for i in cv.index]); ax.set_ylim(len(cv) - 0.5, -0.5)
ax.tick_params(axis='y', length=0, pad=1)
ax.set_xlabel('Cells with CNV support (%)')
for i, (t, r) in enumerate(cv.iterrows()):
    ax.text(r.pct_cnv + 2, i, f'{r.pct_cnv:.0f}', va='center', ha='left')
ax.set_xlim(0, 78)
for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
clean(ax, keep=('bottom',))
source('a', pd.concat([cb.assign(**{'CNV-supported %': cv.pct_cnv, 'cells': cv.n})], axis=1).rename_axis('tissue').reset_index(),
       'Basis of the inferred malignant call per tissue type: counts of cells called from copy number and '
       'expression, copy number alone, expression alone, or metastatic site; and the percentage of inferred '
       'malignant cells with copy-number support. The scatter shows the two expression scores for every thyrocyte.')

# ================================================================ b: malignant UMAP, annotated
Y0 = 47
letter(fig, 'b', 1, Y0)
ax = ax_mm(fig, 4, Y0 + 3, 64, 55)
c = M.state.map(fcol).fillna('#e5e5e5')
order = np.argsort(M.state.isin(rob).values, kind='stable')
umap_ax(ax, M.umapc_1.values, M.umapc_2.values, c.values, s=0.5, order=order)
cen = M[M.state.isin(rob)].groupby('state')[['umapc_1', 'umapc_2']].median()
from adjustText import adjust_text
tx = [ax.text(r.umapc_1, r.umapc_2, num[s], ha='center', va='center', fontweight='bold') for s, r in cen.iterrows()]
# adjust_text's own randomness is seeded, but its solution still shifts by a pixel or two between
# runs because it measures text through the renderer. Solve once, then reuse the saved positions, so
# the figure and its Source Data cannot drift apart. Delete the file to re-solve.
_POS = f'{ROOT}/results/v3_figures/data/fig2_umap_label_pos.json'
if os.path.exists(_POS):
    _p = json.load(open(_POS))
    for _t in tx:
        if _t.get_text() in _p:
            _t.set_position(_p[_t.get_text()])
else:
    adjust_text(tx, ax=ax, expand=(1.2, 1.3))
    json.dump({_t.get_text(): list(map(float, _t.get_position())) for _t in tx},
              open(_POS, 'w'), indent=1)
umap_arrows(ax)
axl = ax_mm(fig, 3, Y0 + 59, 74, 6); axl.axis('off')
axl.legend(handles=[Patch(facecolor='#e5e5e5', lw=0, label='Excluded label')],
           loc='upper left', ncol=1, labelspacing=0.3, handletextpad=0.3, borderaxespad=0,
           handlelength=1.0)
source('b', M[['umapc_1', 'umapc_2', 'state']].assign(
    state_label=lambda d: d.state.map(LAB),
    plotted_as=lambda d: np.where(d.state.isin(rob), 'state colour', 'grey (excluded label)')).rename_axis('cell').reset_index(),
       f'Malignant-compartment UMAP of all {len(M):,} malignant thyrocytes from untreated PTC, coloured by '
       'state; the number at each cluster is the state median. Grey, cells of the four labels excluded by '
       'the transcriptional-complexity filter.')

# ================================================================ c: meta-programmes, named (MP x state)
letter(fig, 'c', 80, Y0)
OV = pd.DataFrame({m: [len(set(SS[s]) & set(MPg[m])) / len(SS[s]) for s in rob] for m in mps}, index=rob).T
# the curator's publication label, set in malignant_state_names; the computed name the enrichment test produced is
# kept in table_mp_names.tsv and in the Source Data below
# The patient count rides on the label because recurrence is very uneven across the seven (36 down
# to 4 patients) and nothing else in the panel shows it: without it all seven rows read as equally
# established. It sits on a second line in grey so the name stays the thing the eye lands on.
MPLAB = {m: f"{m}  " + ANN['meta_programmes'][m]['label'] for m in mps}
MPW = {m: MPLAB[m] + f"\n{ANN['meta_programmes'][m]['n_patients']} patients" for m in mps}
ax = ax_mm(fig, 122, Y0 + 9, len(rob) * 3.5, len(mps) * 5.6)
im = ax.imshow(OV.values, cmap='Greys', vmin=0, vmax=0.8, aspect='auto', interpolation='nearest')
ax.set_yticks(range(len(mps))); ax.set_yticklabels([MPW[m] for m in mps], linespacing=1.25)
for t in ax.get_yticklabels():
    t.set_multialignment('right')      # flush with the axis, under the end of the name
ax.set_ylim(len(mps) - 0.5, -0.5); ax.tick_params(axis='y', length=0, pad=2)
ax.set_xticks(range(len(rob))); ax.set_xticklabels([num[s] for s in rob])
ax.xaxis.set_ticks_position('top'); ax.tick_params(axis='x', length=0, pad=1)
for sp in ax.spines.values(): sp.set_visible(False)
for i in range(len(mps)):
    for j in range(len(rob)):
        if OV.values[i, j] >= 0.2:
            ax.text(j, i, f'{int(round(OV.values[i, j] * 25))}', ha='center', va='center',
                    color='w' if OV.values[i, j] > 0.35 else 'k')
text_mm(fig, 118, Y0 + 5.5, 'State', ha='right')
cbar(fig, im, 122, Y0 + 9 + len(mps) * 5.6 + 4, 21, 2.2, label='Signature genes in programme (%)',
     ticks=[0, 0.4, 0.8], ticklabels=['0', '40', '80'])
source('c', OV.rename(index=lambda m: f"{m} {ANN['meta_programmes'][m]['label']} "
                              f"[enrichment test: {ANN['meta_programmes'][m]['computed_name']}]").rename(columns=dict(enumerate([LAB[s] for s in rob])))
       .set_axis([LAB[s] for s in rob], axis=1).rename_axis('meta_programme').reset_index(),
       'Fraction of each state’s 25 signature genes among the 50 genes of each NMF meta-programme '
            '(programmes from >= 3 patients); numbers are shared genes, shown when >= 5. Each programme '
            'carries the curator label and, beside it, the name the hypergeometric test against 96 '
            'published gene sets produced. Overlap with a published set is resemblance, not identity.')

# Panel d - the fraction of malignant cells per sample in each of the seven manually cellular state
# families - was removed on 26 Dec 2026 with the families themselves. It had no family-independent
# form: the quantity it showed was defined by the grouping. Nothing replaces it; panels e and f,
# which were previously e and f, are now d and e. The withdrawn panel and its Source Data are in
# results/v3_figures/superseded/malignant_families_2026-12-26/.

# ================================================================ d, e: one row block, one label column
Y2 = 114
XL, GP = 50, 2.6
# Fig. 2d is a curated representative marker panel, as is conventional in single-cell atlas
# papers - not an exhaustive ranking. Two genes per state (one where a second adds nothing),
# chosen to be biologically informative for that state's assigned identity. Each is either a
# ranked marker of the state or a member of the published reference set the state is named for
# (TCGA TDS, Reactome R-HSA-209968, Puram Table S7, MSigDB hallmarks); no gene list is assembled
# here. Several names rest on genes that fall below any top-N marker cut - COX7C and NDUFA4 for
# M1, HERPUD1 for M2, NFKBIA for M16 - which is why a mechanical ranking could not carry them.
# TSHR and NKX2-1 are shown once and read in both directions: elevated in M14, depleted in M11.
# Expression values are unmodified. The complete ranked marker lists are in Supplementary Table
# S5a and the full programme scores for every state in panel e and Supplementary Table S7c.
CURATED = [
    ('COX7C',    'M1  oxidative phosphorylation, Hallmark'),
    ('NDUFA4',   'M1  oxidative phosphorylation, Hallmark'),
    ('HERPUD1',  'M2  unfolded protein response, Hallmark'),
    ('DNAJB9',   'M2  unfolded protein response, Hallmark'),
    ('KRT19',    'M4  ranked marker 1'),
    ('LAMC2',    'M4  partial EMT, Puram Table S7'),
    ('DUOX2',    'M5  thyroxine biosynthesis, Reactome'),
    ('DIO2',     'M5  thyroxine biosynthesis, Reactome'),
    ('DST',      'M6  ranked marker 1, cell adhesion'),
    ('EPHA4',    'M6  ranked marker 2, cell adhesion'),
    ('SPOCK2',   'M7  ranked marker 1, matrix proteoglycan'),
    ('IGFBP7',   'M7  matrix-associated'),
    ('CD74',     'M8  interferon gamma response, Hallmark'),
    ('HLA-DRB1', 'M8  interferon gamma response, Hallmark'),
    ('CSRNP1',   'M9  ranked marker, inflammatory'),
    ('CHI3L1',   'M9  ranked marker, inflammatory'),
    ('S100A6',   'M11 ranked marker 1'),
    ('CTSB',     'M12 lysosomal protease'),
    ('CTSD',     'M12 lysosomal protease'),
    ('MT1F',     'M13 metallothionein'),
    ('MT1X',     'M13 metallothionein'),
    ('TSHR',     'M14 high / M11 low - thyroid differentiation, TCGA TDS'),
    ('NKX2-1',   'M14 high / M11 low - thyroid differentiation, TCGA TDS'),
    ('NFKBIA',   'M16 TNF / NF-kB signalling, Hallmark'),
    ('CLU',      'M17 secreted glycoprotein'),
    ('WFDC2',    'M17 secreted glycoprotein'),
    ('S100A2',   'M18 ranked marker 1, basal'),
    ('TP63',     'M18 basal transcription factor'),
    ('STMN1',    'M19 ranked marker 1'),
    ('TOP2A',    'M19 G2-M checkpoint, Hallmark'),
]
genes = [g for g, _ in CURATED]
missing = [g for g in genes if g not in DOT.columns]
assert not missing, 'not in the expression matrix: %s' % missing

# All twelve scored reference programmes, not a selection. Every column is a published signature,
# reproduced exactly; see Supplementary Table S11d.
PANEL = ['Thyroid differentiation (TDS)', 'Thyroxine biosynthesis (Reactome)',
         'Partial EMT (Puram 2017)', 'E2F targets', 'G2-M checkpoint',
         'Interferon gamma response', 'TNF / NF-kB signalling', 'Hypoxia',
         'Unfolded protein response', 'mTORC1 signalling', 'Glycolysis',
         'Oxidative phosphorylation']
PSHORT = ['Differentiation', 'Thyroxine', 'Partial EMT', 'E2F targets', 'G2-M', 'Interferon-\u03b3',
          'TNF / NF-\u03baB', 'Hypoxia', 'Unfolded protein', 'mTORC1', 'Glycolysis', 'OxPhos']

# d and e share one row block and one state-label column: at 30 curated genes both fit the
# 180 mm width side by side, so the sixteen states are read once across marker and programme
# evidence. Both label strips hang below the rows.
letter(fig, 'd', 1, Y2)
ax = ax_mm(fig, XL, Y2 + 6, len(genes) * GP, len(rob) * RH)
sc_ = dotplot(ax, DOT.loc['mean'], DOT.loc['frac'], genes, rob, cmap='Reds', smax=20)
state_axis(ax, swatch_x=-0.009)
source('d', dot_source(DOT.loc['mean'], DOT.loc['frac'], genes, rob, 'state')
            .assign(state_label=lambda d: d.state.map(LAB),
                    selected_for=lambda d: d.gene.map(dict(CURATED))),
       'Dot plot of 30 curated representative genes, about two per state, across all sixteen states '
            'with unmodified expression values; values as Fig. 1f. Each gene is a ranked marker of the '
            'state or a member of the published reference set the state is named for; the selected_for '
            'column gives which.')

XE = XL + len(genes) * GP + 6
letter(fig, 'e', XE - 7, Y2)
SCm = PSC.pivot(index='state', columns='programme', values='mean_centred').loc[rob, PANEL]
SCq = PSC.pivot(index='state', columns='programme', values='FDR').loc[rob, PANEL]
ax2 = ax_mm(fig, XE, Y2 + 6, len(PANEL) * 3.8, len(rob) * RH)
# Colour saturates at +/- 0.6 rather than at the observed maximum of 1.97. On the full range the
# cycling state's E2F (+1.97) and G2-M (+1.54) scores set the scale and every other cell washes
# out - including the +0.19 oxidative-phosphorylation and +0.16 unfolded-protein-response scores
# behind the names of M1 and M2. Only 3 of the 192 cells exceed 0.6, and each prints its value.
VCLIP = 0.6
vmax = VCLIP
im = ax2.imshow(SCm.values, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto', interpolation='nearest')
ax2.set_ylim(len(rob) - 0.5, -0.5); ax2.set_yticks([])
ax2.set_xticks(range(len(PANEL))); ax2.set_xticklabels(PSHORT, rotation=90)
ax2.tick_params(axis='x', length=0, pad=1)
for sp in ax2.spines.values(): sp.set_visible(False)
# Cells beyond the clip are marked, not labelled: at 3.8 mm per column a '+2.0' and the
# '+1.5' beside it overlap, and shrinking the text below 8 pt would break the journal's
# minimum. The three values are given in the legend and in the Source Data instead.
OFF = []
for i in range(len(rob)):
    for j in range(len(PANEL)):
        v = SCm.values[i, j]
        if abs(v) > VCLIP:
            ax2.text(j, i, '*', ha='center', va='center_baseline', color='w', fontsize=FS + 1)
            OFF.append(f'{LAB[rob[i]]} {PSHORT[j]} {v:+.1f}')
        elif SCq.values[i, j] < 0.05:
            ax2.text(j, i, '\u00b7', ha='center', va='center', color='k', fontsize=FS + 3)
print('off-scale cells:', '; '.join(OFF))
source('e', PSC[PSC.programme.isin(PANEL)].assign(state_label=lambda d: d.state.map(LAB)),
       'Reference programme scores per state. Score is the mean of genes z-scored across patient x '
            'state pseudobulk profiles (patients with >= 20 cells in the state), then centred within '
            'patient, so a value is high relative to the other states of the same patient. Dots mark BH '
            'FDR < 0.05 (one-sample t across patients). All twelve scored programmes are shown; none is '
            'selected. Colour saturates at +/- 0.6; the 3 of 192 cells beyond it carry their unclipped '
            'values here.')

# Each key sits directly below the block it belongs to, clear of the rotated label strips:
# the dot key under d, the programme-score bar under e and exactly as wide as e's columns.
YL = Y2 + 6 + len(rob) * RH + 24
dot_legend(fig, sc_, XL, YL, smax=20, w=18)
cbar(fig, im, XE, YL + 3, 38, 2.2, label='Programme score',   # 38 not 45.6: the '>= 0.6' tick label overhangs the bar end
     ticks=[-vmax, 0, vmax], ticklabels=[f'\u2264 -{vmax}', '0', f'\u2265 {vmax}'])
text_mm(fig, XE, YL + 11, '\u00b7  BH FDR < 0.05', ha='left')
text_mm(fig, XE, YL + 15, '*  off the colour scale', ha='left')

save(fig, 'Fig2_malignant_states')
print('states', len(rob), 'genes', len(genes), 'meta-programmes', len(mps), 'H', H)
