"""Merge per-sample singlets into one AnnData.

layers['counts_raw']  submitter counts after QC and doublet removal
layers['counts']      DecontX-decontaminated counts (used for normalisation, clustering and markers)
obs: QC metrics, scDblFinder score, DecontX contamination, clinical annotation, and analysis flags:
  core_set     primary / paratumour / normal / treatment-naive LN metastasis. Recurrent treated LN and distant
               metastases stay in the atlas (for cell-state discovery) but are excluded from invasion/N-stage analyses.
  meta_verified  False for GSE281736, whose GSM-to-patient mapping was inferred from GEO order (to be confirmed).
"""
import os, sys
import numpy as np, pandas as pd, anndata as ad, scipy.io as sio, scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.cell_qc import MT13, PROC as V2, QC_OUT as OUT, VER, mtx_path as _mtx, sample_sheet

ann = sample_sheet()
shared = pd.read_csv(f'{V2}/shared_genes.tsv', header=None)[0].values
q1 = pd.read_csv(f'{OUT}/table_qc_step1_cell_filter.tsv', sep='\t').set_index('sample')
parts, rows, zero_filled = [], [], {}
for _, r in ann.iterrows():
    d = f"{V2}/samples/{r['sample']}"
    genes = pd.read_csv(f'{d}/genes.tsv', header=None)[0].values
    bc_all = pd.read_csv(f'{d}/barcodes.tsv', header=None)[0].values
    raw = sio.mmread(_mtx(f'{d}/matrix.mtx')).T.tocsr()
    dec = sio.mmread(_mtx(f'{d}/decontx_matrix.mtx')).T.tocsr()
    bc = pd.read_csv(f'{d}/decontx_barcodes.tsv', header=None)[0].values
    fl = pd.read_csv(f'{d}/cell_flags.tsv', sep='\t').set_index('barcode')
    raw = raw[pd.Index(bc_all).get_indexer(bc)]
    gi = pd.Index(genes).get_indexer(shared)          # -1 = gene not listed in this library -> zero counts
    have = gi >= 0
    def take(M):
        M = sp.csc_matrix(M, dtype=np.float32)
        out = sp.lil_matrix((M.shape[0], len(shared)), dtype=np.float32).tocsc()
        out[:, np.where(have)[0]] = M[:, gi[have]]
        return sp.csr_matrix(out)
    a = ad.AnnData(X=take(dec), obs=pd.DataFrame(index=bc), var=pd.DataFrame(index=shared))
    a.layers['counts'] = a.X.copy()
    a.layers['counts_raw'] = take(raw)
    zero_filled[r['sample']] = int((~have).sum())
    for c in ann.columns:
        if c not in ('file', 'reader'): a.obs[c] = r[c]
    a.obs['dbl_score'] = fl.loc[bc, 'dbl_score'].values
    a.obs['decontX_contamination'] = fl.loc[bc, 'decontX_contamination'].values
    R = a.layers['counts_raw']
    a.obs['total_counts'] = np.asarray(R.sum(1)).ravel(); a.obs['n_genes'] = np.asarray((R > 0).sum(1)).ravel()
    a.obs['pct_mt'] = np.asarray(R[:, a.var_names.isin(MT13)].sum(1)).ravel() / a.obs.total_counts * 100
    a.obs['pct_ribo'] = np.asarray(R[:, a.var_names.str.match(r'^RP[SL]\d')].sum(1)).ravel() / a.obs.total_counts * 100
    if VER != 'v2':              # memory: keep only DecontX counts in X (raw counts stay in the per-sample files)
        del a.layers['counts_raw'], a.layers['counts']
    parts.append(a)
    rows.append(dict(dataset=r.dataset, sample=r['sample'], patient=r.patient, tissue=r.tissue, barcodes=q1.loc[r['sample'], 'barcodes'],
                     after_cell_qc=q1.loc[r['sample'], 'kept'], doublets=int((fl.dbl_class == 'doublet').sum()),
                     doublet_pct=round((fl.dbl_class == 'doublet').mean() * 100, 1), singlets=len(bc),
                     median_contamination=round(float(np.nanmedian(a.obs.decontX_contamination)), 3),
                     pct_cells_contam_gt_0_3=round(float((a.obs.decontX_contamination > 0.3).mean() * 100), 1),
                     median_umi=int(a.obs.total_counts.median()), median_genes=int(a.obs.n_genes.median())))
A = ad.concat(parts, join='outer', merge='same')
A.obs['core_set'] = A.obs.tissue.isin(['primary', 'paratumor', 'normal', 'LN_met'])
if 'treated' in A.obs:     # v3: PTC invasion analyses use untreated, non-pooled PTC (incl. PTC with Hashimoto's)
    A.obs['core_set'] &= (~A.obs.treated.astype(str).eq('True')) & A.obs.condition.astype(str).isin(['PTC', 'PTC_HT']) & (~A.obs.pooled.astype(str).eq('True'))
pd.Series(zero_filled, name='genes_zero_filled').to_csv(f'{OUT}/table_genes_zero_filled_per_sample.tsv', sep='\t')
A.obs['meta_verified'] = A.obs.dataset != 'GSE281736'
for c in A.obs.columns:
    if A.obs[c].dtype == object: A.obs[c] = A.obs[c].astype(str).astype('category')
A.write_h5ad(f'{V2}/scrna_qc_v2.h5ad', compression='gzip')
Q = pd.DataFrame(rows); Q.to_csv(f'{OUT}/table_qc_per_sample.tsv', sep='\t', index=False)
pd.set_option('display.width', 250); print(Q.to_string(index=False))
tot = Q[['barcodes', 'after_cell_qc', 'doublets', 'singlets']].sum(); print(tot.to_dict(), A.shape)
print(Q.groupby('dataset')[['barcodes', 'after_cell_qc', 'doublets', 'singlets']].sum())
