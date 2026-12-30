"""Supplementary Figs. 1-4 and 7: atlas QC, integration, malignant calling, state tiers, TME markers.

Drawn through figure_style, as the rest of the set is. No titles are set inside the figures; the
journal sets the caption.

The block keys are the pre-renumbering names: S1, S2, S3, S4 and S6 write FigS1_qc,
FigS2_integration, FigS3_malignant_calling, FigS4_state_tiers and FigS7_tme_markers.

Three things these figures do not show, each covered elsewhere: tissue-of-origin composition
(descriptive and confounded by dataset; the per-state tissue mix is in Supplementary Table S5a),
the GSE60542 evaluation panels (superseded by the harmonised evaluation of Supplementary Table
S10a), and the bulk aspirate retention method panels (the two axis criteria are panels d and e of
Supplementary Fig. 12, beside the filter they define).
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

R3 = f'{ROOT}/results'
which = sys.argv[1:] or ['S1', 'S2', 'S3', 'S4', 'S6']   # 'S7' and 'S10' blocks removed
NM = json.load(open(f'{R3}/v3_fna/inputs/state_names.json'))
dss_all = sorted(pd.read_csv(f'{R3}/v3_qc/table_qc_per_sample.tsv', sep='\t').dataset.unique())
DCOL = dict(zip(dss_all, many_colors(len(dss_all))))
rng = np.random.default_rng(0)


def label(ax, s, x=-0.2, y=1.0):
    """Panel letter placed in axes coordinates.

    figure_style's letter() takes millimetres from the page corner, which these GridSpec figures have no
    way to know. The old figure_style had this axes-relative version and these scripts still call it; it
    was removed, which is part of why none of them ran. Restored here rather than in figure_style, so
    nothing new depends on it.
    """
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS_LET, fontweight='bold', ha='left', va='bottom')


def strip(ax, df, col, by='dataset', ylabel='', log=False, hue='tissue'):
    for i, d in enumerate(dss_all):
        x = df[df[by] == d]
        xx = i + rng.uniform(-0.25, 0.25, len(x))
        ax.scatter(xx, x[col], s=6, c=x[hue].map(TISSUE_COL).fillna('#999999'), lw=0, alpha=0.9)
        if len(x): ax.plot([i - 0.3, i + 0.3], [x[col].median()] * 2, color='k', lw=0.6)
    ax.set_xticks(range(len(dss_all))); ax.set_xticklabels(dss_all, rotation=45, ha='right', fontsize=5)
    ax.set_ylabel(ylabel)
    if log: ax.set_yscale('log')


# ================================================================ S1 QC
if 'S1' in which:
    q = pd.read_csv(f'{R3}/v3_qc/table_qc_per_sample.tsv', sep='\t')
    f1 = pd.read_csv(f'{R3}/v3_qc/table_qc_step1_cell_filter.tsv', sep='\t')
    fig = plt.figure(figsize=(W2, 120 * MM)); gs = GridSpec(2, 3, figure=fig, wspace=0.4, hspace=0.75)
    panels = [('median_genes', 'Median genes per cell', True), ('median_umi', 'Median UMIs per cell', True),
              ('median_contamination', 'Median ambient fraction\n(decontX)', False), ('doublet_pct', '% doublets removed\n(scDblFinder)', False)]
    for k, (c, yl, lg) in enumerate(panels):
        ax = fig.add_subplot(gs[k // 3, k % 3]); strip(ax, q, c, ylabel=yl, log=lg); label(ax, 'abcd'[k], x=-0.25)
    # Exclusive attribution. The four criteria in cell_qc_filter are a union - keep = ~(umi | genes | mt |
    # floor) - so raw per-flag counts double-count every barcode that fails more than one: over the
    # atlas they sum to 13.32% where 9.23% of barcodes were removed, which is why they cannot be
    # stacked as a removal rate. qc_removal_attribution re-runs the identical filter and gives each
    # removed barcode to one criterion in the order minimum gene/UMI > mitochondrial > UMI MAD >
    # gene MAD; these
    # segments therefore sum to the barcodes actually removed.
    ax = fig.add_subplot(gs[1, 1])
    X = pd.read_csv(f'{R3}/v5_qc/table_qc_exclusive_attribution.tsv', sep='\t')
    s = X.groupby('dataset')[['barcodes', 'excl_floor', 'excl_mt', 'excl_umi_mad',
                              'excl_genes_mad', 'removed_total']].sum().reindex(dss_all)
    lab = {'excl_floor': 'Minimum gene/UMI thresholds', 'excl_mt': 'Mitochondrial %',
           'excl_umi_mad': 'UMI outlier (MAD)', 'excl_genes_mad': 'Gene outlier (MAD)'}
    left = np.zeros(len(s)); cc = ['#7f8c8d', '#8e44ad', '#e74c3c', '#f39c12']
    for (c, l), col in zip(lab.items(), cc):
        v = 100 * s[c] / s.barcodes
        ax.barh(range(len(s)), v, left=left, color=col, height=0.7, lw=0, label=l)
        left += v.values
    for i, v in enumerate(100 * s.removed_total / s.barcodes):
        ax.text(v + 0.9, i, f'{v:.1f}', va='center', fontsize=4.2, color=GREY_TXT)
    ax.set_yticks(range(len(s))); ax.set_yticklabels(s.index, fontsize=5); ax.invert_yaxis()
    ax.set_xlim(0, 56)
    ax.set_xlabel('% barcodes removed at cell QC\n(each barcode counted once)')
    ax.legend(fontsize=4.8, loc='lower right'); label(ax, 'e', x=-0.45)
    ax = fig.add_subplot(gs[1, 2]); ax.axis('off')
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=TISSUE_COL[t], ms=3.5, label=TISSUE_LAB[t]) for t in TISSUE_COL],
              loc='center left', fontsize=5.5, title='Sample tissue', title_fontsize=6)
    source('a-d', q[['dataset', 'sample', 'tissue', 'median_genes', 'median_umi',
                     'median_contamination', 'doublet_pct']],
           'Per-sample quality metrics, one row per sample: median genes per cell (a), median UMIs '
           'per cell (b), median ambient fraction from decontX (c) and percentage of doublets '
           'removed by scDblFinder (d). Bars in the figure are dataset medians of these values.')
    _e = s.copy()
    for _c in lab: _e[_c.replace('excl_', 'pct_')] = 100 * _e[_c] / _e.barcodes
    _e['pct_removed_total'] = 100 * _e.removed_total / _e.barcodes
    source('e', _e.rename_axis('dataset').reset_index(),
           'Barcodes removed at the per-sample cell-filtering step, by dataset and criterion. '
           'Counts are barcodes; pct_ columns are the percentages plotted, each barcode attributed '
           'to one criterion in the order minimum gene/UMI thresholds, mitochondrial fraction, UMI '
           'outlier, gene outlier, so the segments sum to pct_removed_total. barcodes is every '
           'barcode in the matrix as deposited.')
    save(fig, 'FigS1_qc', 'supp')

# ================================================================ S2 integration
if 'S2' in which:
    B = pd.read_csv(f'{R3}/v3_atlas/table_integration_benchmark.tsv', sep='\t').set_index('Embedding')
    C1 = pd.read_csv(f'{R3}/v3_states/check1_tumour_vs_paratumour_separation.tsv', sep='\t')
    # Explicit margins, so the rotated metric names and the embedding names both fit. The three
    # metric blocks are named on the axis rather than in an embedded heading.
    fig = plt.figure(figsize=(W2, 78 * MM))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.75, 1, 1], wspace=0.75,
                  left=0.165, right=0.975, bottom=0.32, top=0.87)
    ax = fig.add_subplot(gs[0])
    met = ['Isolated labels', 'KMeans NMI', 'KMeans ARI', 'Silhouette label', 'cLISI', 'BRAS', 'iLISI', 'KBET', 'Graph connectivity',
           'PCR comparison', 'Batch correction', 'Bio conservation', 'Total']
    emb = {'X_pca': 'PCA (uncorrected)', 'X_harmony_ds_sample': 'Harmony (dataset + sample)', 'X_harmony_sample': 'Harmony (sample), used'}
    M = B.loc[list(emb), met].astype(float)
    im = ax.imshow(M.values, cmap='YlGnBu', vmin=0, vmax=1, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): ax.text(j, i, f'{M.values[i, j]:.2f}', ha='center', va='center', fontsize=4.8, color='w' if M.values[i, j] > 0.6 else 'k')
    ax.set_xticks(range(len(met))); ax.set_xticklabels(met, rotation=55, ha='right', fontsize=5)
    ax.set_yticks(range(3)); ax.set_yticklabels(list(emb.values()), fontsize=5.5)
    for x_ in (4.5, 9.5): ax.axvline(x_, color='w', lw=1.2)
    for x0, x1, t in [(0, 4, 'Bio conservation'), (5, 9, 'Batch correction'), (10, 12, 'Aggregate')]:
        ax.text((x0 + x1) / 2, -0.75, t, ha='center', va='bottom', fontsize=5.4, fontweight='bold')
    ax.set_ylim(2.5, -1.1)
    label(ax, 'a', x=-0.42, y=1.02)
    for sp in ax.spines.values(): sp.set_visible(False)
    # label beside the bar, not under it: under it there is no room left below the rotated names
    cax = fig.add_axes([0.255, 0.075, 0.10, 0.014])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, 0.5, 1])
    cb.ax.tick_params(labelsize=4.5, pad=1.2)
    fig.text(0.248, 0.082, 'Metric score', ha='right', va='center', fontsize=5)
    for k, (col, ttl) in enumerate([('AUROC', 'Classifier AUROC'), ('kNN purity', 'kNN purity')]):
        ax = fig.add_subplot(gs[k + 1])
        a = C1[f'{col} | uncorrected PCA']; b = C1[f'{col} | Harmony (sample), used for clustering']
        for i in range(len(C1)): ax.plot([0, 1], [a[i], b[i]], color='#999999', lw=0.5)
        ax.scatter(np.zeros(len(a)), a, s=10, c='#c0392b', zorder=3); ax.scatter(np.ones(len(b)), b, s=10, c='#2e86c1', zorder=3)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['Uncorrected', 'Harmony'], fontsize=5.5); ax.set_xlim(-0.4, 1.4)
        ax.set_ylabel(f'{ttl},\ntumour vs paratumour thyrocytes', fontsize=5.8)
        ax.set_title(f'median {a.median():.3f} \u2192 {b.median():.3f}  (n = {len(C1)})', fontsize=5.8)
        label(ax, 'bc'[k], x=-0.42, y=1.02)
    source('a', M.rename_axis('embedding').reset_index().assign(
               embedding=lambda d: d.embedding.map(emb)),
           'scib-metrics scores for each embedding, as printed in the heatmap. Five bio-conservation '
           'metrics, five batch-correction metrics, and the three aggregates: Batch correction and '
           'Bio conservation are unweighted means within group, Total is 0.6 x bio + 0.4 x batch. '
           'All on a 0-1 scale.')
    source('b-c', C1,
           'Separability of inferred malignant thyrocytes from uncontaminated paratumour or normal '
           'thyrocytes of the same patient, under the uncorrected PCA embedding and under the '
           'Harmony embedding used for clustering. One row per patient. AUROC columns are panel b '
           'and kNN purity columns are panel c; the grey lines in the figure join the two columns '
           'of one row.')
    save(fig, 'FigS2_integration', 'supp')

# ================================================================ S3 malignant calling
if 'S3' in which:
    CB = pd.read_csv(f'{R3}/v3_malignant/table_call_basis_by_tissue.tsv', sep='\t')
    CP = pd.read_csv(f'{R3}/v3_malignant/table_cnv_per_patient.tsv', sep='\t')
    PC = pd.read_csv(f'{R3}/v3_malignant/table_paratumour_contamination.tsv', sep='\t')
    # No panel titles (the journal forbids them inside illustrations) and no parenthetical asides on
    # the axes: what the scales mean and how the thresholds behave belongs in the legend.
    fig = plt.figure(figsize=(W2, 80 * MM))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.2, 1, 1], wspace=0.62,
                  left=0.175, right=0.955, bottom=0.31, top=0.95)

    ax = fig.add_subplot(gs[0])
    cols = ['CNV + expression', 'CNV only', 'CNV (ATC, dedifferentiated)', 'expression only', 'metastasis site only', 'not malignant']
    cc = ['#922b21', '#e74c3c', '#7b241c', '#f5b7b1', '#5d6d7e', '#d5d8dc']
    g = CB.groupby('tissue')[cols].sum(); g = g.loc[[t for t in TISSUE_COL if t in g.index]]
    gn = g.div(g.sum(1), axis=0); left = np.zeros(len(g))
    for c, col in zip(cols, cc):
        ax.barh(range(len(g)), gn[c], left=left, color=col, height=0.7, lw=0, label=c); left += gn[c].values
    ax.set_yticks(range(len(g))); ax.set_yticklabels([f'{TISSUE_LAB[t]} ({int(g.loc[t].sum() / 1000)}k)' for t in g.index], fontsize=5.3)
    ax.invert_yaxis(); ax.set_xlabel('Fraction of thyrocytes')
    ax.legend(fontsize=4.8, loc='upper left', bbox_to_anchor=(-0.34, -0.22), ncol=2,
              columnspacing=0.8, handlelength=0.9, handletextpad=0.4, labelspacing=0.35,
              frameon=False)
    label(ax, 'a', x=-0.40)

    ax = fig.add_subplot(gs[1])
    q = CP.dropna(subset=['n_mes_queried']); q = q[q.n_mes_queried > 0].sort_values('mes_pos_old_rule', ascending=False)
    y = np.arange(len(q))
    ax.barh(y - 0.2, q.mes_pos_old_rule, height=0.38, color='#bdbdbd', label='CNV score threshold')
    ax.barh(y + 0.2, q.mes_pos_clone_matched, height=0.38, color='#c0392b', label='And epithelial CNV clone')
    for i, (_, r_) in enumerate(q.iterrows()):
        if str(r_.epi_clone_ok) != 'True': ax.text(max(r_.mes_pos_old_rule, 1) * 1.15, i, 'no clone', fontsize=4.5, va='center', color='#555555')
    ax.set_xscale('symlog', linthresh=10)
    ax.axvline(10, color='#bbbbbb', lw=0.4, ls=(0, (1, 2)))
    ax.set_yticks(y); ax.set_yticklabels(q.patient.str.replace('GSE', ''), fontsize=4.8); ax.invert_yaxis()
    ax.set_xlabel('Mesenchymal-like cells called malignant')
    ax.legend(fontsize=4.6, loc='lower right', frameon=False, handlelength=0.9,
              handletextpad=0.4, labelspacing=0.35)
    label(ax, 'b', x=-0.45)

    ax = fig.add_subplot(gs[2])
    p = PC[PC.n >= 20].sort_values('cnv_pos')
    SZ = lambda n: 3.0 + 27.0 * np.sqrt(np.asarray(n, float) / 6600.0)   # point area, defined once
    ax.scatter(p.ref_rate * 100, p.cnv_pos * 100, s=SZ(p.n),
               c=np.where(p.tumour_contaminated, '#c0392b', '#58d68d'), lw=0.3, edgecolor='k')
    for _, r_ in p[p.tumour_contaminated].iterrows():      # label inward near the right edge
        rt = r_.ref_rate * 100
        ax.text(rt - 0.05 if rt > 0.7 else rt + 0.05, r_.cnv_pos * 100, r_['sample'],
                fontsize=4.8, ha='right' if rt > 0.7 else 'left', va='center')
    ax.axhline(20, ls='--', lw=0.5, color='#777777')
    xs = np.linspace(0, 1.05, 100)
    ax.plot(xs, np.maximum(5 * xs, 1.0), lw=0.5, color='#777777', ls=(0, (1, 2)))
    ax.text(-0.04, 21.5, '20%', fontsize=4.5, ha='left', color='#555555')
    ax.text(-0.04, 5.0, '5 \u00d7 reference', fontsize=4.5, ha='left', color='#555555')
    KEY = [100, 1000, 5000]
    hs = [Line2D([], [], ls='', marker='o', mfc='#d5d8dc', mec='k', mew=0.3,
                 markersize=float(np.sqrt(SZ(k)))) for k in KEY]
    ax.legend(hs, [f'{k:,}' for k in KEY], fontsize=4.6, loc='upper left',
              bbox_to_anchor=(0.30, 0.82), frameon=False, labelspacing=0.85,
              handletextpad=0.5, borderpad=0.2,
              title='Thyrocytes per sample', title_fontsize=4.8)
    ax.set_xlim(-0.08, 1.13)
    ax.set_xlabel('% CNV-positive in reference cells')
    ax.set_ylabel('% CNV-positive paratumour thyrocytes')
    label(ax, 'c', x=-0.35)
    source('a', gn.rename(index=TISSUE_LAB).rename_axis('tissue').reset_index().assign(
               n_thyrocytes=g.sum(1).values),
           'Basis of the malignant call as a fraction of the thyrocytes of each tissue; the six '
           'categories are exclusive and sum to 1 within a row. n_thyrocytes is the denominator.')
    source('b', q[['patient', 'n_mes_queried', 'mes_pos_old_rule', 'mes_pos_clone_matched',
                   'epi_clone_ok']],
           'Mesenchymal-like cells called malignant in each anaplastic sample, under the CNV score '
           'threshold alone and with the additional requirement of a matching epithelial CNV clone. '
           'Samples with epi_clone_ok other than True are marked "no clone" in the figure.')
    source('c', p[['sample', 'n', 'ref_rate', 'cnv_pos', 'tumour_contaminated']].assign(
               pct_cnv_pos_paratumour=lambda d: 100 * d.cnv_pos,
               pct_cnv_pos_reference=lambda d: 100 * d.ref_rate),
           'Paratumour contamination screen, one row per sample with at least 20 paratumour '
           'thyrocytes. The two pct_ columns are the plotted axes and n is the point area. '
           'tumour_contaminated is the rule applied in the figure: at least 20 thyrocytes, a '
           'paratumour CNV-positive rate above 20%, and that rate more than five times the '
           "sample's own reference rate.")
    save(fig, 'FigS3_malignant_calling', 'supp')

# ================================================================ S4 state QC / tiers
if 'S4' in which:
    comps = ['Malignant', 'TNK', 'Myeloid', 'B', 'Stroma', 'Endothelial']
    T = pd.concat([pd.read_csv(f'{R3}/v3_states/table_states_{c}.tsv', sep='\t').assign(comp=c) for c in comps])
    T = T[T.state.isin(TIERS.index)]; T['tier'] = T.state.map(TIERS.tier)
    TC = TIER_COL
    # The tier rule compares a state's median to the compartment's median over CELLS, so normalise by
    # that and not by the median of the state medians: otherwise the 0.6 line in panel a sits in
    # different units from the criterion it draws, and four retained states appear to violate it.
    G0 = load_cells().groupby('state_comp', observed=True)[['n_genes', 'pct_ribo']].median()
    fig = plt.figure(figsize=(W2, 165 * MM))
    gs = GridSpec(3, 3, figure=fig, wspace=0.52, hspace=0.78, left=0.105, right=0.98, top=0.96, bottom=0.085)
    met = [('median_genes', 'Median genes\n(\u00d7 compartment median)', 'n_genes'), ('median_ribo', 'Median ribosomal %\n(\u00d7 compartment median)', 'pct_ribo'),
           ('median_stress', 'Median stress score', None), ('n_patients_ge20', 'Patients with ≥ 20 cells', None),
           ('top_dataset_share', 'Top-dataset share of cells', None)]
    for k, (c, yl, rel) in enumerate(met):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        for i, cp in enumerate(comps):
            d = T[T.comp == cp]; v = d[c] / G0.loc[cp, rel] if rel else d[c]
            ax.scatter(i + rng.uniform(-0.25, 0.25, len(d)), v, s=7, c=d.tier.map(TC), lw=0.2, edgecolor='#555555')
        ax.set_xticks(range(len(comps))); ax.set_xticklabels([STATECOMP_LAB[c] for c in comps], rotation=40, ha='right', fontsize=5.3)
        ax.set_ylabel(yl)
        if c == 'median_genes': ax.axhline(0.6, ls='--', lw=0.4, color='#777777')
        if c == 'top_dataset_share': ax.axhline(0.6, ls='--', lw=0.4, color='#777777')
        if c == 'n_patients_ge20': ax.axhline(3, ls='--', lw=0.4, color='#777777')
        label(ax, 'abcde'[k], x=-0.42)
    ax = fig.add_subplot(gs[1, 2]); ax.axis('off')
    # The internal tier names read as jargon in a figure key, so they are spelled out for the reader.
    TIER_LAB = {'robust': 'Retained', 'excluded (curation)': 'Excluded after curation',
                'low-quality': 'Low quality', 'not robust': 'Insufficient recurrence'}
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=TC[k], ms=4, label=v)
                       for k, v in TIER_LAB.items()],
              loc='upper left', fontsize=5.5, title='Tier', title_fontsize=6)
    AU = pd.read_csv(f'{R3}/v3_states/annotation/state_audit.tsv', sep='\t', index_col=0)
    AU = AU[AU.index.isin(TIERS.index)]; AU['tier'] = AU.index.map(TIERS.tier)
    AU = AU[AU.tier.isin(['robust', 'provisional', 'excluded (curation)'])]
    ex = AU.tier == 'excluded (curation)'
    def aud(ax, x, y, xl, yl, hl=None, vl=None, keep=(), manual=None):
        # keep: retained states that fall beyond a line. They are labelled too, so that a reader is
        # not left to guess why a green point sits on the far side of a dashed guide.
        ax.scatter(AU.loc[~ex, x], AU.loc[~ex, y], s=6, c='#1a9e77', lw=0, alpha=0.8)
        ax.scatter(AU.loc[ex, x], AU.loc[ex, y], s=14, c=TIER_COL['excluded (curation)'], lw=0.3, edgecolor='k')
        ax.scatter(AU.loc[list(keep), x], AU.loc[list(keep), y], s=14, c='#1a9e77', lw=0.5, edgecolor='k')
        from adjustText import adjust_text
        man = manual or {}
        nm = lambda k: k.replace('Endothelial', 'Endo').replace('Myeloid', 'Mye')
        for k, (fx, dy, ha, va) in man.items():      # two labels adjust_text cannot separate
            ax.text(AU.loc[k, x] * fx, AU.loc[k, y] + dy, nm(k), fontsize=4.6, ha=ha, va=va)
        tx = [ax.text(AU.loc[k, x], AU.loc[k, y], nm(k), fontsize=4.6)
              for k in list(AU.index[ex]) + list(keep) if k not in man]
        adjust_text(tx, ax=ax, expand=(1.5, 1.9), arrowprops=dict(arrowstyle='-', lw=0.3, color='#777777'))
        if hl is not None: ax.axhline(hl, ls='--', lw=0.4, color='#777777')
        if vl is not None: ax.axvline(vl, ls='--', lw=0.4, color='#777777')
        ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax = fig.add_subplot(gs[2, 0])
    aud(ax, 'genes_rel', 'dbl_rel', 'Median genes (relative)', 'Median doublet score (relative)',
        hl=1.6, keep=('B_14',))
    label(ax, 'f', x=-0.38)
    ax = fig.add_subplot(gs[2, 1])
    aud(ax, 'foreign_vs_peers', 'foreign_frac', 'Foreign-lineage marker expression\n(fold vs other states in compartment)',
        'Fraction expressing foreign markers', hl=0.3, vl=3, keep=('Myeloid_14',),
        manual={'Endothelial_15': (1.0, -0.045, 'center', 'top'),
                'Myeloid_14': (1.0, 0.035, 'center', 'bottom')})
    ax.set_xscale('log'); label(ax, 'g', x=-0.3)
    ax = fig.add_subplot(gs[2, 2])
    aud(ax, 'ribo_rel', 'n_specific_markers', 'Median ribosomal % (relative)', 'Non-housekeeping genes\nin top-10 markers',
        vl=1.25)
    label(ax, 'h', x=-0.38)
    # Panels a-e plot d[c] divided by the compartment's cell-level median where one is named in
    # met, so both the raw metric and the plotted ratio are exported.
    _ae = T[['state', 'comp', 'tier'] + [c for c, _, _ in met]].copy()
    for _c, _, _rel in met:
        if _rel: _ae[f'{_c}_rel_to_compartment'] = _ae[_c] / _ae.comp.map(G0[_rel])
    source('a-e', _ae,
           'Tier diagnostics for every candidate state, one row per state: median genes per cell '
           '(a), median ribosomal percentage (b), median stress score (c), patients contributing at '
           'least 20 cells (d) and the share of cells from the largest contributing dataset (e). '
           'The _rel_to_compartment columns are the values plotted in a and b, the raw median '
           "divided by that compartment's median over cells.")
    source('f-h', AU[['genes_rel', 'dbl_rel', 'foreign_vs_peers', 'foreign_frac', 'ribo_rel',
                      'n_specific_markers', 'tier']].rename_axis('state').reset_index(),
           'The three curation scatters, one row per state: median doublet score against median '
           'genes (f, both relative to compartment), fraction of cells expressing foreign-lineage '
           'markers against the fold difference in those markers over other states of the '
           'compartment (g), and non-housekeeping genes among the top 10 markers against median '
           'ribosomal percentage (h). Labelled points in the figure are the states excluded at '
           'curation, plus the retained states that fall beyond a guide line.')
    save(fig, 'FigS4_state_tiers', 'supp')

# ================================================================ S5 tissue composition per state
if 'S6' in which:
    DOT = pd.read_parquet(f'{DATA}/dot_state.parquet')
    mk = json.load(open(f'{R3}/v3_states/state_markers_v3c.json'))
    tier = json.load(open(f'{R3}/v3_fna/inputs/state_tier.json'))
    _HI = pd.read_csv(f'{R3}/v5_states/table_population_hierarchy.tsv', sep='\t')
    S2P = dict(zip(_HI.state, _HI.population))
    # Rows carry the reading name (id, naming marker, identity); the computational id and the
    # pipeline label stay in Table S5a and in the code.
    from state_annotation.canonical_population_markers import CANON, naming_genes, display_name
    rowlab = lambda s_: display_name(s_, ANN_LABEL.get(s_, ''), S2P.get(s_))

    # T/NK and myeloid take the full page width: with the established markers added they carry ~46
    # genes each, and in a two-column grid neither the symbols nor the row names fit.
    RH = 1.95
    LAYOUT = [('TNK', 52.0, 178.0, 7.0), ('Myeloid', 52.0, 178.0, 74.0),
              ('B', 40.0, 86.0, 143.0), ('Stroma', 128.0, 178.0, 143.0),
              ('Endothelial', 40.0, 86.0, 189.0)]
    fig = newfig(247)
    for k, (g, x0, x1, y0) in enumerate(LAYOUT):
        st = sorted([s for s in tier if s.rsplit('_', 1)[0] == g],
                    key=lambda s: (S2P.get(s, 'zz'), int(s.split('_')[-1])))
        # Genes, in population order: the established markers of each population first, then for
        # each of its states the gene it is named after. Drawing only the top two or three
        # discovered genes left 42 of the 87 states without the gene in their own name, and showed
        # no canonical marker for any identity. The full 25-gene discovered list is in Table S5a.
        genes, seen = [], set()
        def add(x):
            if x and x not in seen and x in DOT.columns:
                seen.add(x); genes.append(x)
        for pop in dict.fromkeys(S2P.get(s, 'zz') for s in st):
            for x in CANON.get(pop, [])[:5]: add(x)
            for s in [s_ for s_ in st if S2P.get(s_, 'zz') == pop]:
                for x in naming_genes(s, ANN_LABEL.get(s, '')): add(x)
        ax = ax_mm(fig, x0, y0, x1 - x0, len(st) * RH)
        sc_ = dotplot(ax, DOT.loc['mean'], DOT.loc['frac'], genes, st, smax=9)
        ax.set_yticklabels([rowlab(s) + (' \u2020' if ANN_FLAG.get(s) else '') for s in st], fontsize=4.6)
        # a rule between populations, so the grouping is visible and not only implied by the names
        for bnd in np.cumsum([sum(1 for s in st if S2P.get(s) == p) for p in
                              dict.fromkeys(S2P.get(s) for s in st)])[:-1]:
            ax.axhline(bnd - 0.5, color='#c8c8c8', lw=0.4)
        ax.tick_params(axis='x', labelsize=max(3.6, min(4.6, 1.95 * (x1 - x0) / max(len(genes), 1))))
        text_mm(fig, x0, y0 - 3.0, f'{STATECOMP_LAB[g]} ({len(st)} states)', fontweight='bold', fontsize=6.5)
        letter(fig, 'abcde'[k], x0 - 38 if x0 > 100 else 0, y0 - 6)
        # The colour dotplot() draws is the mean min-max scaled per gene within the panel, so the
        # scaled value is exported beside the mean and the fraction it is derived from.
        _m = DOT.loc['mean'].loc[st, genes].astype(float)
        _f = DOT.loc['frac'].loc[st, genes].astype(float)
        _sc = (_m - _m.min()) / (_m.max() - _m.min()).replace(0, 1)
        source('abcde'[k],
               pd.DataFrame({'state': np.repeat(st, len(genes)),
                             'display_name': np.repeat([rowlab(s_) for s_ in st], len(genes)),
                             'population': np.repeat([S2P.get(s_, '') for s_ in st], len(genes)),
                             'gene': genes * len(st),
                             'mean_expression': _m.values.ravel(),
                             'scaled_mean_plotted': _sc.values.ravel(),
                             'fraction_expressing': _f.values.ravel()}),
               f'{STATECOMP_LAB[g]} compartment, {len(st)} states by {len(genes)} genes, one row '
               'per state-gene pair. mean_expression is the mean log-normalised expression; '
               'scaled_mean_plotted is that value min-max scaled per gene within this panel, which '
               'is the dot colour; fraction_expressing is the dot area.')

    # keys, in the free space beside the endothelial panel
    KX = 100.0
    cax = ax_mm(fig, KX, 205.0, 22.0, 1.8)
    cb = fig.colorbar(sc_, cax=cax, orientation='horizontal', ticks=[0, 1])
    cb.ax.tick_params(labelsize=4.5, pad=1)
    text_mm(fig, KX, 199.0, 'Scaled mean expression\n(per gene, within panel)', fontsize=5, linespacing=1.2)
    kax = ax_mm(fig, KX, 213.0, 22.0, 7.0); kax.axis('off')
    for i, fr in enumerate((0.25, 0.5, 0.75, 1.0)):
        kax.scatter(i, 0.45, s=fr * 9, c='#7f7f7f', lw=0.3, edgecolor='#404040')
        kax.text(i, -0.55, f'{int(fr * 100)}', ha='center', va='top', fontsize=4.6)
    kax.set_xlim(-0.6, 3.6); kax.set_ylim(-1.4, 1.2)
    text_mm(fig, KX, 212.0, 'Fraction of cells expressing (%)', fontsize=5)
    text_mm(fig, KX, 228.0, '\u2020 long-transcript-rich state', fontsize=5, color=GREY_TXT)
    save(fig, 'FigS7_tme_markers', 'supp')

# The all-119-signatures heatmap (key 'S7', FigS10) was dropped:
# every effect estimate, CI and FDR it showed is in Supplementary Table S9a, and the heatmap
# also mixed atlas cellular states with cell-restricted pathway signatures on one axis.
# The single-cell FNA capture figure (key 'S10') moved to scripts/figures/figure_s13_scfna_capture.py on
# review: it needed the mm layout, and its titles inside the illustration had to go.
