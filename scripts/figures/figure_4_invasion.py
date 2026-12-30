"""Fig. 4 - cellular programmes associated with invasive thyroid cancer, at two resolutions.

Design:
  * the primary nodal endpoint N1_strict is used throughout, as in every analysis from
    nodal_endpoint_definition.py onward; the original N1 definition is kept in the source data for
    comparison;
  * the 32 biological populations of Fig. 3 are tested alongside the 103 cellular states, so the
    figure says whether an association belongs to one state or is shared across its population;
  * covariate robustness, external evaluation and the power simulation are supplementary
    (Supplementary Fig. 10 and Supplementary Tables S10a and S10c).

Each population against the range over its member states is a question about clustering resolution
rather than about biology, so it is not drawn here; that comparison is in
v5_association/table_population_vs_member_states.tsv.

  a    nodal versus extrathyroidal association, all 119 fine-grained signatures
  b    the strongest nodal associations among the fine-grained signatures, one per compartment and
       direction
  c    the same test on the 32 populations
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *
from state_annotation.population_layer import POP

A5 = f'{ROOT}/results/v5_association'
EP = 'N1_strict'
T = pd.read_csv(f'{A5}/table_association_two_resolutions.tsv', sep='\t')
NAMES = json.load(open(f'{ROOT}/results/v3_fna/inputs/state_names.json'))
NAME2RAW = {v: k for k, v in NAMES.items()}
MAL = json.load(open(f'{ROOT}/results/v5_states/state_annotation.json'))['states']
S2P = {s: p for c in POP.values() for p, ss in c.items() for s in ss}
P2C = {p: c for c, v in POP.items() for p in v}
PLIST = [p for c in POP for p in POP[c]]
CORD = ['Malignant thyrocyte', 'T/NK', 'Myeloid', 'B', 'Plasma', 'Fibroblast', 'Pericyte/SMC', 'Endothelial']

def popcomp(p):
    """The Fig. 1 compartment a population is drawn in, so c and d use the same colours as a and b."""
    c = P2C[p]
    if c == 'TNK': return 'T/NK'
    if c == 'B': return 'Plasma' if p == 'Plasma cell' else 'B'
    if c == 'Stroma': return 'Pericyte/SMC' if p in ('Pericyte', 'Smooth muscle') else 'Fibroblast'
    return c

def biolabel(sig):
    """Name cells as Figs. 2 and 3 do, through the shared figure_style helper so Figs. 4 and 5 agree."""
    raw = NAME2RAW.get(sig)
    if raw is None:
        return sig.split('-restricted: ')[-1] + '  (pathway)'
    if raw in MAL:
        return f"M{raw.split('_')[1]}  {MAL[raw]['short']}"
    return bio_label(raw, S2P)


W = T[(T.endpoint == EP) & (T.tier == 'fine')].set_index('signature')
We = T[(T.endpoint == 'ETE') & (T.tier == 'fine')].set_index('signature').reindex(W.index)
P = T[(T.endpoint == EP) & (T.tier == 'population')].set_index('signature')
W['comp'] = W.compartment.replace({'TNK': 'T/NK'})
W['col'] = W.comp.map(COMP_COL).fillna('#777777')
W['lab'] = [biolabel(k) for k in W.index]


sigN, sigE = W.FDR < 0.05, We.FDR < 0.05

st = W[sigN].copy(); st['up'] = st.OR > 1

H = 165
fig = newfig(H)
NPAT, NPOS = int(W.n.max()), int(W.n_pos.max())
# The two endpoints are fitted on different patients: the nodal model on N1_strict, the ETE model
# on every patient carrying an ETE annotation. Both denominators are carried into the Source Data,
# because the panel plots one against the other and a single n would be read as covering both.
NPAT_E, NPOS_E = int(We.n.max()), int(We.n_pos.max())

# ================================================================ a: nodal vs extrathyroidal
letter(fig, 'a', 0, 0)
ax = ax_mm(fig, 14, 5, 74, 68)
x, y = np.log2(W.OR), np.log2(We.OR)
sig = sigN | sigE
for kind, mk, s1, s2 in (('state', 'o', 9, 12), ('cell-restricted pathway', 'D', 7, 9)):
    m = W.kind == kind
    ax.scatter(x[m & ~sig], y[m & ~sig], facecolor='w', edgecolor=W.col[m & ~sig], s=s1, marker=mk, lw=0.6, zorder=2)
    ax.scatter(x[m & sig], y[m & sig], c=W.col[m & sig], s=s2, marker=mk, lw=0, zorder=3)
ax.axhline(0, color='#9a9a9a', lw=0.5, zorder=0); ax.axvline(0, color='#9a9a9a', lw=0.5, zorder=0)
ax.text(0.03, 0.97, f'r = {np.corrcoef(x, y)[0, 1]:.2f}\n{int(sigN.sum())} of {len(W)} nodal at FDR < 0.05',
        transform=ax.transAxes, va='top')
ax.set_xlabel('log$_2$ OR per SD, nodal metastasis'); ax.set_ylabel('log$_2$ OR per SD, extrathyroidal extension')
lg = ax_mm(fig, 99, 64, 80, 20); lg.axis('off')
comps = [c for c in CORD if c in set(W.comp)]
h = comp_handles(comps, marker='o', ms=4) + [
    Line2D([], [], marker='o', ls='', mfc='k', mec='k', ms=4, label='Cellular state'),
    Line2D([], [], marker='D', ls='', mfc='k', mec='k', ms=3.5, label='Cell-restricted pathway'),
    Line2D([], [], marker='o', ls='', mfc='w', mec='k', mew=0.6, ms=4, label='FDR \u2265 0.05')]
lg.legend(handles=h, loc='upper left', ncol=2, columnspacing=1.2, handletextpad=0.3, borderaxespad=0)
source('a', W.assign(log2OR_nodal=x, log2OR_ETE=y, FDR_ETE=We.FDR, OR_ETE=We.OR,
                     n_ETE=We.n, n_pos_ETE=We.n_pos)[
    ['kind', 'comp', 'lab', 'n', 'n_pos', 'OR', 'FDR', 'n_ETE', 'n_pos_ETE', 'OR_ETE', 'FDR_ETE']]
    .rename(columns={'comp': 'compartment', 'lab': 'label', 'OR': 'OR_nodal', 'FDR': 'FDR_nodal',
                     'n': 'n_nodal', 'n_pos': 'n_pos_nodal'})
    .rename_axis('signature').reset_index(),
    f'Adjusted odds ratio per SD for nodal metastasis (N1_strict: any pN1 against pN0 with a documented '
    f'nodal examination; n = {NPAT}, {NPOS} positive) and for extrathyroidal extension (n = {NPAT_E}, '
    f'{NPOS_E} positive), for all {len(W)} fine-grained signatures. The two endpoints are fitted on '
    'different patients, so each carries its own denominator: n_nodal / n_pos_nodal and n_ETE / '
    'n_pos_ETE. Logistic '
    'regression adjusted for ABSOLUTE purity, age, sex, BRAF V600E and non-classical histology. '
    f'Benjamini-Hochberg within endpoint across these {len(W)}.')

# Panel b - the seven manually curated malignant state families, tested as their own tier - was
# removed on 26 Dec 2026 with the families themselves. It has no family-independent form: the tier
# it plotted was defined by the grouping. The malignant compartment is tested state by state in
# panel a, which is unchanged. The withdrawn panel and its Source Data are in
# results/v3_figures/superseded/malignant_families_2026-12-26/. Panel c is now panel b.

# ================================================================ b: the population resolution
Y, RH = 88, 3.4
PORD = [p for p in PLIST if p in P.index]
PORD = sorted(PORD, key=lambda p: (CORD.index(popcomp(p)), -P.OR[p]))
PCOL = {p: COMP_COL.get(popcomp(p), '#777777') for p in PORD}

letter(fig, 'b', 0, Y - 6)
# Two columns of 16: one column of 32 rows leaves most of the page width empty.
NCOL, PER = 2, (len(PORD) + 1) // 2
XAX = [(40, 44), (130, 44)]
axs = []
for ci in range(NCOL):
    sub = PORD[ci * PER:(ci + 1) * PER]
    x0, w = XAX[ci]
    a = ax_mm(fig, x0, Y, w, PER * RH)
    axs.append(a)
    for i_, p in enumerate(sub):
        r = P.loc[p]
        a.plot([r.lo, r.hi], [i_, i_], color='k', lw=0.7)
        a.scatter(r.OR, i_, marker='s', s=12, c=[PCOL[p]], edgecolor='k',
                  lw=0.5 if r.FDR < 0.05 else 0.0, zorder=3)
    a.axvline(1, color='#9a9a9a', lw=0.5, ls=(0, (2, 2)), zorder=0)
    a.set_xscale('log', base=2); a.set_xticks([0.5, 1, 2]); a.set_xticklabels(['0.5', '1', '2'])
    a.minorticks_off()
    a.set_xlim(min(0.48, P.lo.min() * 0.95), max(2.1, P.hi.max() * 1.05))
    a.set_yticks(range(len(sub)))
    a.set_yticklabels([f'{p}{"  *" if P.FDR[p] < 0.05 else ""}' for p in sub], fontsize=6.8)
    a.set_ylim(PER - 0.5, -0.5); a.tick_params(axis='y', length=0, pad=9)
    for i_, p in enumerate(sub):
        a.scatter(-0.022, i_, transform=a.get_yaxis_transform(), marker='s', s=11,
                  c=[PCOL[p]], lw=0, clip_on=False)
    a.set_xlabel('OR per SD, nodal metastasis (95% CI)')
key = ax_mm(fig, 40, Y + PER * RH + 11, 90, 8); key.axis('off')
key.legend(handles=[Line2D([], [], marker='s', ls='', mfc='#777777', mec='k', mew=0.6, ms=3.6,
                           label='FDR < 0.05 (black outline, and * on the label)'),
                    Line2D([], [], marker='s', ls='', mfc='#777777', mec='none', ms=3.6,
                           label='not significant')],
           loc='upper left', ncol=2, handletextpad=0.4, borderaxespad=0, columnspacing=1.4)
source('b', P.loc[PORD, ['compartment', 'n', 'n_pos', 'n_genes', 'OR', 'lo', 'hi', 'p', 'FDR']]
    .assign(display_compartment=[popcomp(p) for p in PORD]).rename_axis('population').reset_index(),
    'The same model and endpoint as a, applied to the 32 biological populations of Fig. 3. '
            'Population signatures are the top 25 patient-level markers of each population against the '
            'rest of its own compartment, derived as the state signatures were. Benjamini-Hochberg across '
            'these 32, a family declared separately from the 119 fine-grained signatures. Black outline '
            'and *, FDR < 0.05.')

save(fig, 'Fig4_invasion_association')
print(f'endpoint {EP} n {NPAT} pos {NPOS} | fine sig {int(sigN.sum())}/{len(W)} | '
      f'population sig {int((P.FDR < 0.05).sum())}/{len(P)} | H {H}')
