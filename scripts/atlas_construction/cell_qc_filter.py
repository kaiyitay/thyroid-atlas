"""Per-sample, platform-aware cell QC (Heumos et al. 2023, Nat Rev Genet; Germain et al. 2020).

For every sample separately (each has its own depth, chemistry and submitter pre-filter):
  * outliers on log1p(total UMI) and log1p(genes detected): beyond 5 median absolute deviations (MAD) either side
  * mitochondrial fraction (13 protein-coding MT- genes, identical for 10x and BD Rhapsody): > median + 3 MAD,
    with an absolute cap of 25% and no cell removed below 10% (so well-behaved samples are not over-trimmed)
  * absolute floor: >= 200 genes and >= 500 UMI (the 10x submitters' own floor), applied to every platform
Writes each sample's filtered raw counts (MatrixMarket) for doublet detection and ambient-RNA correction in R
(doublets_and_ambient_rna.R), and a per-sample QC table with the cells removed by each rule.
"""
import os, sys
import numpy as np, pandas as pd, scipy.io as sio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.cell_qc import PROC, QC_OUT, MT13, sample_sheet, load, mad_out

V2, OUT = PROC, QC_OUT
os.makedirs(f'{V2}/samples', exist_ok=True)
os.makedirs(OUT, exist_ok=True)
ann = sample_sheet()

rows, keep_genes = [], None
DETECTED_ONLY = {'GSE163203', 'GSE158291', 'GSE232237'}
fig, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
ann = ann.fillna({'reader': 'v2'})
for i, r in ann.iterrows():
    a = load(r)
    tot = np.asarray(a.X.sum(1)).ravel(); ng = np.asarray((a.X > 0).sum(1)).ravel()
    mt = a.var_names.isin(MT13); pmt = np.asarray(a.X[:, mt].sum(1)).ravel() / np.maximum(tot, 1) * 100
    o_umi, (ulo, uhi) = mad_out(np.log1p(tot), 5); o_gen, (glo, ghi) = mad_out(np.log1p(ng), 5)
    o_mt, mthi = mad_out(pmt, 3, 'upper'); mthr = float(np.clip(mthi, 10, 25)); o_mt = pmt > mthr
    floor = (ng < 200) | (tot < 500)
    keep = ~(o_umi | o_gen | o_mt | floor)
    rows.append(dict(dataset=r.dataset, sample=r['sample'], patient=r.patient, tissue=r.tissue, barcodes=a.n_obs,
                     removed_umi_mad=int(o_umi.sum()), removed_genes_mad=int(o_gen.sum()), removed_mt=int(o_mt.sum()),
                     removed_floor=int(floor.sum()), kept=int(keep.sum()), pct_kept=round(keep.mean() * 100, 1),
                     umi_window=f'{np.expm1(ulo):.0f}-{np.expm1(uhi):.0f}', genes_window=f'{np.expm1(glo):.0f}-{np.expm1(ghi):.0f}',
                     mt_threshold=round(mthr, 1), median_umi_kept=int(np.median(tot[keep])), median_genes_kept=int(np.median(ng[keep])),
                     median_mt_kept=round(float(np.median(pmt[keep])), 2)))
    for ax, v, lab in zip(axes, [np.log10(tot + 1), np.log10(ng + 1), pmt], ['log10 UMI', 'log10 genes', '% mito (13 genes)']):
        ax.scatter(np.full(len(v), i) + np.random.uniform(-0.3, 0.3, len(v)), v, s=0.2, c=np.where(keep, '#4393c3', '#d6604d'), rasterized=True)
        ax.set_ylabel(lab)
    a = a[keep].copy()
    a.obs_names = [f"{r.dataset}_{r['sample']}_{b}" for b in a.obs_names]
    d = f"{V2}/samples/{r['sample']}"; os.makedirs(d, exist_ok=True)
    sio.mmwrite(f'{d}/matrix.mtx', a.X.T.tocsc().astype(np.float32), field='real')   # genes x cells for R
    pd.Series(a.var_names).to_csv(f'{d}/genes.tsv', index=False, header=False)
    pd.Series(a.obs_names).to_csv(f'{d}/barcodes.tsv', index=False, header=False)
    # gene universe from libraries that report every annotated gene; detected-only formats (Microwell-seq dge,
    # BD WTA long tables, GSE232237 counts) list only genes with counts, so absent genes are zeros, not missing
    if r.dataset not in DETECTED_ONLY:
        keep_genes = set(a.var_names) if keep_genes is None else keep_genes & set(a.var_names)
    print(rows[-1], flush=True)
axes[-1].set_xticks(range(len(ann))); axes[-1].set_xticklabels(ann['sample'], rotation=90, fontsize=6)
axes[0].set_title('Per-sample QC (blue kept, red removed): 5-MAD UMI/genes, 3-MAD mito (10-25% cap), floor 200 genes / 500 UMI', fontsize=9, loc='left')
fig.tight_layout(); fig.savefig(f'{OUT}/figQC1_per_sample_qc.png', dpi=150); plt.close(fig)
Q = pd.DataFrame(rows); Q.to_csv(f'{OUT}/table_qc_step1_cell_filter.tsv', sep='\t', index=False)
pd.Series(sorted(keep_genes)).to_csv(f'{V2}/shared_genes.tsv', index=False, header=False)
print(Q.groupby('dataset')[['barcodes', 'kept']].sum(), '\nshared genes', len(keep_genes))
