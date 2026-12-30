"""Shared publication style for the v3 figures (Communications Biology).

Journal rules applied here (Communications Biology formatting guidelines, checked 14 Dec 2026):
  - lettering in Arial/Helvetica, 8-12 pt, minimal variation in size -> all text 8 pt, panel letters 10 pt bold
  - no titles or captions inside figures (explanations go in the legends, FIGURE_LEGENDS.md)
  - panels labelled with lowercase letters
  - all lines >= 0.3 pt (here >= 0.5 pt); lettering contrast >= 4.5:1 (text is black or #404040, never coloured)
  - colour is not the only cue where it carries meaning (markers / hatching / direct labels)
  - halftone + line art >= 600 dpi -> scatter clouds are rasterised at 600 dpi inside a vector PDF; editable fonts

Layout: every figure is 180 mm wide; axes are placed in millimetres from the top-left corner (ax_mm) so that
panels share column edges and gutters, and panel letters (letter) sit at the top-left of each panel's box.
"""
import os
import re
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
FIG = f'{ROOT}/results/v3_figures'
DATA = f'{FIG}/data'
for d in ('main', 'supp', 'data', 'tables'):
    os.makedirs(f'{FIG}/{d}', exist_ok=True)

MM = 1 / 25.4
W2, W1 = 180 * MM, 88 * MM          # double / single column width (in)
FS, FS_LET = 8, 10                  # all lettering 8 pt; panel letters 10 pt bold
GREY_TXT = '#404040'                # secondary text (contrast 10:1 on white)
LW = 0.6                            # default line width (pt)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
    'legend.fontsize': FS, 'legend.title_fontsize': FS, 'legend.frameon': False, 'legend.borderaxespad': 0.2,
    'legend.handletextpad': 0.4, 'legend.labelspacing': 0.3, 'legend.handlelength': 1.0, 'legend.borderpad': 0.2,
    'axes.linewidth': LW, 'xtick.major.width': LW, 'ytick.major.width': LW, 'xtick.minor.width': 0.5,
    'ytick.minor.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5,
    'ytick.minor.size': 1.5, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': 'k', 'axes.labelcolor': 'k',
    'xtick.color': 'k', 'ytick.color': 'k', 'text.color': 'k',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': 600, 'figure.dpi': 150,
    'axes.titleweight': 'normal', 'lines.linewidth': 0.8, 'patch.linewidth': 0.5, 'axes.labelpad': 2,
    'hatch.linewidth': 0.5, 'mathtext.default': 'regular',
})

# ---------------------------------------------------------------- one palette per compartment, used in every figure
COMP_COL = {
    'Malignant thyrocyte': '#c0392b', 'Non-malignant thyrocyte': '#f1948a', 'Thyrocyte': '#e6786b',
    'T/NK': '#2e86c1', 'B': '#7d3c98', 'Plasma': '#bb8fce', 'Myeloid': '#e67e22', 'Mast': '#148f77', 'pDC': '#a04000',
    'Fibroblast': '#7e5109', 'Pericyte/SMC': '#b9770e', 'Endothelial': '#c71585', 'Unresolved': '#bdbdbd',
    'Low-quality': '#d5d8dc',
}
COMP_SHORT = {'Malignant thyrocyte': 'Malignant', 'Non-malignant thyrocyte': 'Non-malignant thyrocyte', 'T/NK': 'T/NK',
              'B': 'B', 'Plasma': 'Plasma', 'Myeloid': 'Myeloid', 'Mast': 'Mast', 'pDC': 'pDC', 'Fibroblast': 'Fibroblast',
              'Pericyte/SMC': 'Pericyte/SMC', 'Endothelial': 'Endothelial'}
# state compartments (the 6 state-discovery compartments) -> palette key
SCOMP_COL = {'Malignant': COMP_COL['Malignant thyrocyte'], 'TNK': COMP_COL['T/NK'], 'Myeloid': COMP_COL['Myeloid'],
             'B': COMP_COL['B'], 'Stroma': COMP_COL['Fibroblast'], 'Endothelial': COMP_COL['Endothelial']}
TISSUE_COL = {'primary': '#c0392b', 'paratumor': '#58d68d', 'LN_met': '#2874a6', 'LN_met_recurrent': '#85c1e9',
              'distant_met': '#1b2631', 'benign_nodule': '#f4d03f', 'normal': '#abebc6'}
TISSUE_LAB = {'primary': 'Primary tumour', 'paratumor': 'Paratumour', 'LN_met': 'LN metastasis',
              'LN_met_recurrent': 'Recurrent LN metastasis', 'distant_met': 'Distant metastasis',
              'benign_nodule': 'Benign nodule', 'normal': 'Normal thyroid'}
READ_COL = {'retained, lesion/tissue-derived': '#1a9e77', 'coherent but blood-confounded': '#e6ab02',
            'coherent only along technical background axis': '#7570b3', 'lost in FNA': '#d95f02',
            'not coordinated in tissue': '#bdbdbd'}
READ_LAB = {'retained, lesion/tissue-derived': 'Retained', 'coherent but blood-confounded': 'Blood-confounded',
            'coherent only along technical background axis': 'Technical axis', 'lost in FNA': 'Lost in FNA',
            'not coordinated in tissue': 'Not coordinated in tissue'}
STATECOMP_LAB = {'Malignant': 'Malignant', 'TNK': 'T/NK', 'Myeloid': 'Myeloid', 'Stroma': 'Stroma',
                 'Endothelial': 'Endothelial', 'B': 'B/plasma', 'Malignant_ATC': 'ATC malignant'}
UP, DOWN = '#b2182b', '#2166ac'
NA_COL = '#ffffff'                  # missing cells are white with grey hatching (see hatch_na)


def many_colors(n):
    base = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('tab20b').colors) + list(plt.get_cmap('Set3').colors)
    return [base[i % len(base)] for i in range(n)]


# ---------------------------------------------------------------- millimetre layout
def newfig(h_mm, w_mm=180):
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    fig._wmm, fig._hmm = w_mm, h_mm
    return fig


def ax_mm(fig, x, y, w, h, **kw):
    """axes whose plotting area starts x mm from the left and y mm from the top, w x h mm"""
    W, H = fig._wmm, fig._hmm
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def letter(fig, s, x, y):
    """bold lowercase panel letter with its top-left corner at (x, y) mm"""
    fig.text(x / fig._wmm, 1 - y / fig._hmm, s, fontsize=FS_LET, fontweight='bold', va='top', ha='left')


def text_mm(fig, x, y, s, **kw):
    kw.setdefault('fontsize', FS); kw.setdefault('va', 'top')
    return fig.text(x / fig._wmm, 1 - y / fig._hmm, s, **kw)


def clean(ax, keep=('left', 'bottom')):
    for k, sp in ax.spines.items(): sp.set_visible(k in keep)


def hatch_na(ax, mask, color='#9a9a9a'):
    """hatch the cells of an imshow heatmap where mask is True (missing / not estimable)"""
    for i, j in zip(*np.where(mask)):
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc='w', ec=color, hatch='//////', lw=0))


def swatch_labels(ax, labels, colors, axis='y', size=3.2, pad=1.0):
    """put a small coloured square next to each tick label (black text + colour key)"""
    fig = ax.figure
    if axis == 'y':
        ax.tick_params(axis='y', pad=size + pad + 1.5)
        for i, c in enumerate(colors):
            ax.scatter([-0.0], [i], transform=ax.get_yaxis_transform(), marker='s', s=size ** 2 * 1.4, c=[c],
                       clip_on=False, lw=0, zorder=5)
    return ax


def comp_handles(comps, marker='s', ms=5):
    return [Line2D([], [], marker=marker, ls='', mfc=COMP_COL[c], mec='none', ms=ms, label=COMP_SHORT.get(c, c)) for c in comps]


def cbar(fig, im, x, y, w, h, label='', ticks=None, orient='horizontal', ticklabels=None):
    cax = ax_mm(fig, x, y, w, h)
    cb = fig.colorbar(im, cax=cax, orientation=orient)
    cb.outline.set_linewidth(0.5); cb.ax.tick_params(length=2, width=0.5, pad=1)
    if ticks is not None: cb.set_ticks(ticks)
    if ticklabels is not None: cb.set_ticklabels(ticklabels)
    if label:
        if orient == 'horizontal': cax.set_title(label, fontsize=FS, pad=2, loc='left')
        else: cb.set_label(label)
    return cb


# ---------------------------------------------------------------- source data
SOURCE = {}       # panel -> (DataFrame, description); filled by source(), written by save()


def source(panel, df, desc):
    """record the exact data plotted in a panel, for the Source Data file of this figure"""
    SOURCE[panel] = (df.copy(), desc)


def write_source(name, sub):
    if not SOURCE: return
    os.makedirs(f'{FIG}/source_data', exist_ok=True)
    fig_no = name.split('_')[0].replace('Fig', '')
    tag = f'Fig{fig_no}' if sub == 'main' else f'SuppFig{fig_no.replace("S", "")}'
    nice = f'Fig. {fig_no}' if sub == 'main' else f'Supplementary Fig. {fig_no.replace("S", "")}'
    out = f'{FIG}/source_data/SourceData_{tag}.xlsx'
    with pd.ExcelWriter(out, engine='openpyxl') as W:
        idx = pd.DataFrame([dict(Tab=f'{tag}{p}'[:31], Panel=f'{nice}{p}', Contents=d, Rows=len(df)) for p, (df, d) in SOURCE.items()])
        pd.DataFrame([[f'Source Data for {nice}'], ['One tab per panel.']]).to_excel(
            W, sheet_name='Contents', index=False, header=False)
        idx.to_excel(W, sheet_name='Contents', index=False, startrow=3)
        for p, (df, d) in SOURCE.items():
            df = df.copy().rename(columns=lambda c: TISSUE_LAB.get(c, str(c).replace('|', '_')))
            for c in df.columns:
                if df[c].dtype.kind == 'f': df[c] = df[c].round(5)
            if 'tissue' in df: df['tissue'] = df.tissue.map(lambda t: TISSUE_LAB.get(t, t))
            sh = f'{tag}{p}'[:31]
            pd.DataFrame([[f'{nice}{p}'], [d]]).to_excel(W, sheet_name=sh, index=False, header=False)
            df.to_excel(W, sheet_name=sh, index=False, startrow=3)
    SOURCE.clear()
    print('source data', out)


def save(fig, name, sub='main'):
    """vector PDF (editable Arial, rasterised point clouds at 600 dpi) + 300 dpi PNG preview, at exact size"""
    fig.savefig(f'{FIG}/{sub}/{name}.pdf', dpi=600)
    fig.savefig(f'{FIG}/{sub}/{name}.png', dpi=300)
    plt.close(fig)
    print('saved', f'{sub}/{name}')
    write_source(name, sub)


# ---------------------------------------------------------------- embeddings and dot plots
def umap_ax(ax, x, y, c, s=0.3, rasterized=True, order=None, alpha=1.0):
    idx = np.random.default_rng(0).permutation(len(x)) if order is None else order
    ss = np.asarray(s)[idx] if np.ndim(s) else s          # per-point sizes follow the draw order
    ax.scatter(np.asarray(x)[idx], np.asarray(y)[idx], c=np.asarray(c, dtype=object)[idx].tolist(), s=ss, lw=0,
               rasterized=rasterized, alpha=alpha)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_aspect('equal', adjustable='datalim')


def umap_arrows(ax, txt=('UMAP1', 'UMAP2'), L=0.14):
    ax.annotate('', xy=(L, 0.0), xytext=(0, 0), xycoords='axes fraction', arrowprops=dict(arrowstyle='-|>', lw=0.6, color='k', mutation_scale=5))
    ax.annotate('', xy=(0.0, L), xytext=(0, 0), xycoords='axes fraction', arrowprops=dict(arrowstyle='-|>', lw=0.6, color='k', mutation_scale=5))
    ax.text(L + 0.01, 0.0, txt[0], transform=ax.transAxes, va='center', ha='left')
    ax.text(0.0, L + 0.01, txt[1], transform=ax.transAxes, rotation=90, ha='center', va='bottom')


def dotplot(ax, mean, frac, genes, groups, cmap='Reds', smax=30, zscore=True):
    m = mean.loc[groups, genes].astype(float); f = frac.loc[groups, genes].astype(float)
    if zscore:
        m = (m - m.min()) / (m.max() - m.min()).replace(0, 1)
    X, Y = np.meshgrid(np.arange(len(genes)), np.arange(len(groups)))
    sc_ = ax.scatter(X.ravel(), Y.ravel(), s=f.values.ravel() * smax, c=m.values.ravel(), cmap=cmap, vmin=0, vmax=1,
                     lw=0.3, edgecolor='#404040')
    ax.set_xticks(range(len(genes))); ax.set_xticklabels(genes, rotation=90, fontstyle='italic')
    ax.set_yticks(range(len(groups))); ax.set_yticklabels(groups)
    ax.set_xlim(-0.6, len(genes) - 0.4); ax.set_ylim(len(groups) - 0.4, -0.6)
    ax.tick_params(length=0, pad=1)
    for sp in ax.spines.values(): sp.set_visible(False)
    return sc_


def dot_legend(fig, sc_, x, y, smax=30, fracs=(0.25, 0.5, 0.75, 1.0), w=24):
    """size legend (top) and colour bar (below) stacked vertically, left edges aligned at x mm"""
    text_mm(fig, x, y, 'Fraction expressing')
    lax = ax_mm(fig, x, y + 4.5, w, 5); lax.axis('off'); lax.set_xlim(-0.5, len(fracs) - 0.5); lax.set_ylim(-1, 1)
    for i, fr in enumerate(fracs):
        lax.scatter(i, 0.3, s=fr * smax, c='#7f7f7f', lw=0)
        lax.text(i, -1.4, f'{int(fr * 100)}', ha='center', va='top')
    cb = cbar(fig, sc_, x, y + 20, w * 0.85, 2.2, label='Scaled mean expression', ticks=[0, 1])
    return cb


def dot_source(mean, frac, genes, groups, gname='group'):
    """long table of a dot plot: mean log-normalised expression, the min-max scaled value plotted as colour, and
    the fraction of cells expressing (dot size)"""
    m = mean.loc[groups, genes].astype(float); f = frac.loc[groups, genes].astype(float)
    ms = (m - m.min()) / (m.max() - m.min()).replace(0, 1)
    out = pd.DataFrame({gname: np.repeat(groups, len(genes)), 'gene': np.tile(genes, len(groups)),
                        'mean_log_norm_expression': m.values.ravel(), 'scaled_mean_colour': ms.values.ravel(),
                        'fraction_expressing_size': f.values.ravel()})
    return out


# ---------------------------------------------------------------- state names
_ANN = pd.read_csv(f'{ROOT}/results/v3_states/annotation/state_annotation.tsv', sep='\t', keep_default_na=False).set_index('state')
from state_annotation import canonical_population_markers as _NOM
ANN_LABEL, ANN_FAMILY, ANN_FLAG, ANN_DESC = _ANN.label.to_dict(), _ANN.family.to_dict(), _ANN.flag.to_dict(), _ANN.description.to_dict()
TIERS = pd.read_csv(f'{ROOT}/results/v3_states/annotation/state_tiers_curated.tsv', sep='\t', index_col=0)
TIERS = TIERS[~TIERS.tier.str.startswith('moved')]
TIER_COL = {'robust': '#1a9e77', 'provisional': '#66c2a5', 'excluded (curation)': '#e08214', 'low-quality': '#9e9e9e', 'not robust': '#4a6274'}


def short(name, with_id=False):
    """TME state -> atlas label, e.g. 'TNK_2 (...)' -> 'CD4_Treg_TNFRSF18' (with_id: 'TNK_2 CD4_Treg_TNFRSF18');
    malignant state -> 'Malignant_4 KRT19/KRT7'"""
    sid = name.split(' (')[0].split(' ')[0]
    if sid in ANN_LABEL:
        return f'{sid} {ANN_LABEL[sid]}' if with_id else ANN_LABEL[sid]
    if ' (' in name:
        a, b = name.split(' (', 1); g = b.rstrip(')').split('/')
        return f'{a} {"/".join(g[:2])}'
    return name


def mal_label(name):
    """'Malignant_11 (S100A6/S100A10/KRT19)' -> 'M11 S100A6/S100A10'"""
    a, b = (name.split(' (', 1) + [''])[:2]
    g = b.rstrip(')').split('/')
    return f'M{a.split("_")[-1]} {"/".join(g[:2])}'.strip()


# The biological name Fig. 2 puts on each malignant state. Fig. 7 names the same states through this
# helper, so the two figures cannot drift apart; where a state matched no reference programme its
# short name is its marker pair, which is why a few entries still read as genes.
_MALANN = json.load(open(f'{ROOT}/results/v5_states/state_annotation.json'))['states']


def mal_name(name, sep='  '):
    """'Malignant_19 (STMN1/TUBA1B/TYMS)' or 'Malignant_19' -> 'M19  Cycling', as in Fig. 2."""
    raw = name.split(' (')[0].strip()
    short = _MALANN.get(raw, {}).get('short')
    if not short:
        return mal_label(name)
    return f'M{raw.split("_")[-1]}{sep}{short}'


# How each Fig. 3 population reads in running text. Figs. 4 and 5 both name cells through bio_label,
# so the two figures cannot drift apart in how they label the same cellular state.
PTEXT = {'Capillary EC': 'capillary endothelium', 'Venous EC': 'venous endothelium',
         'Arterial EC': 'arterial endothelium', 'Lymphatic EC': 'lymphatic endothelium',
         'Angiogenic/tip EC': 'angiogenic/tip endothelium', 'CD4 helper': 'CD4 helper T cells',
         'CD4 Treg': 'regulatory CD4 T cells', 'CD4 naive/memory': 'naive/memory CD4 T cells',
         'CD8 exhausted': 'exhausted CD8 T cells', 'CD8 effector/memory': 'effector/memory CD8 T cells',
         '\u03b3\u03b4 T cell': '\u03b3\u03b4 T cells', 'NK cell': 'NK cells',
         'ILC': 'innate lymphoid cells', 'ISG+ / cycling T': 'ISG+/cycling T cells',
         'Naive/activated B': 'naive/activated B cells', 'Memory B': 'memory B cells',
         'Germinal-centre B': 'germinal-centre B cells', 'Plasma cell': 'plasma cells',
         'Monocyte': 'monocytes', 'Dendritic cell': 'dendritic cells',
         'Resident macrophage': 'resident macrophages', 'C1Q+ macrophage': 'C1Q+ macrophages',
         'Inflammatory macrophage': 'inflammatory macrophages', 'SPP1+ TAM': 'SPP1+ TAMs',
         'GPNMB+ TAM': 'GPNMB+ TAMs', 'Cycling myeloid': 'cycling myeloid cells',
         'Mast cell': 'mast cells', 'Fibroblast': 'fibroblasts',
         'Inflammatory CAF': 'inflammatory CAFs', 'Myofibroblastic CAF': 'myofibroblastic CAFs',
         'Pericyte': 'pericytes', 'Smooth muscle': 'smooth muscle'}
NOPLUS = {'IgG', 'IgA', 'IgM'}          # isotypes and programmes, not surface markers


def bio_label(raw, s2p, with_id=False):
    """Name a state the way Fig. 2 and Supplementary Table S5a do: the Fig. 2 M-number and short
    name for a malignant state, and for a TME state its distinguishing marker and the Fig. 3
    population containing it. `raw` is a state id such as 'TNK_12' or a full 'TNK_12 (IL7R/...)'
    name; `s2p` maps state id -> population. with_id keeps the cluster id, for figures that need it.

    Delegates to canonical_population_markers.display_name, the one implementation, so no figure
    can drift from the supplementary tables. The compact nouns (NOUN, SUBTYPE) are used throughout,
    since they are what the tables publish and what an axis has room for;
    canonical_population_markers also holds the plural running-text forms (NOUN_TEXT, SUBTYPE_TEXT)
    for prose.
    """
    sid = raw.split(' (')[0].split(' ')[0]
    if sid.startswith('Malignant_'):
        # mal_name, not mal_label: the Fig. 2 short name, falling back to the marker pair for the
        # four states that matched no reference programme, which is what Fig. 2 shows for them.
        return mal_name(raw)
    # A state in no population is named by display_name with the top-marker rule of Table S5a.
    return _NOM.display_name(sid, ANN_LABEL.get(sid, ''), s2p.get(sid), with_id=with_id)


# One compact row name for every figure that lists states down an axis, so Supp Figs. 7, 9 and 10
# cannot drift apart: Fig. 2's annotation for a malignant state, parent population plus
# representative marker for a microenvironmental one.
_HIER = pd.read_csv(f'{ROOT}/results/v5_states/table_population_hierarchy.tsv', sep='\t')
STATE_POP = dict(zip(_HIER.state, _HIER.population))


_STATE_ID = re.compile(r'^(?:Malignant|TNK|B|Myeloid|Stroma|Endothelial)(?:_[A-Za-z]+)?_\d+$')


def row_label(raw):
    """'M11  Papillary-like', 'T9  CXCL13+ CD4 helper T'. Non-state names are returned unchanged."""
    sid = raw.split(' (')[0].split(' ')[0]
    if sid.startswith('Malignant_'):
        return mal_name(raw)
    if _STATE_ID.match(sid):
        # .get, not [...]: a state in no population is named by display_name from its top
        # markers, as Table S5a does, rather than falling through to its raw identifier.
        return _NOM.display_name(sid, ANN_LABEL.get(sid, ''), STATE_POP.get(sid))
    return raw


def clean_path(name):
    return (name.replace('Malignant thyrocyte-restricted: ', 'Malig: ').replace('Myeloid-restricted: ', 'Myeloid: ')
            .replace('Fibroblast-restricted: ', 'Fibro: ').replace('T/NK-restricted: ', 'T/NK: ')
            .replace('Endothelial-restricted: ', 'Endo: ').replace('B-restricted: ', 'B: ').replace('HM ', ''))


def load_cells():
    O = pd.read_parquet(f'{DATA}/cells.parquet')
    for c in O.select_dtypes('category').columns:
        O[c] = O[c].astype(str)
    # comp1: the ten compartments as annotated. comp2: the same, with the thyrocytes split by the
    # inferred malignancy call (Fig. 2a) - an assignment made after clustering, not a cluster of its own.
    O['comp1'] = O.compartment
    O['comp2'] = np.where(O.compartment == 'Thyrocyte', np.where(O.malignant, 'Malignant thyrocyte', 'Non-malignant thyrocyte'), O.compartment)
    return O
