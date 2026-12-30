"""The external single-cell validation cohort: loading, embedding and compartment assignment.

The recovery analysis, its two nulls and the specificity analysis all work on the same pooled
external cells, with the same embedding and the same compartment labels, and each of those runs one
compartment per process. The loader is therefore shared, and it caches the compartment assignment
on disk (external_cells_obs.tsv.gz) so that the clustering is done once and every later process
reads the same labels.

These datasets are not re-integrated into the atlas: they are an independent cohort used to ask
whether each atlas state reappears in data that played no part in defining it.
"""
import os, warnings

import numpy as np, pandas as pd, scanpy as sc, anndata as ad, harmonypy, scipy.io as sio

from utils.cell_qc import mtx_path as _mtx
from utils.paths import ROOT

warnings.filterwarnings('ignore')

D, INP = f'{ROOT}/data/processed/v3_external/samples', f'{ROOT}/results/v3_fna/inputs'
SRC = f'{ROOT}/results/v3_external'                       # holds the external sample annotation
# Optional and off by default, so the original run is reproduced exactly when the variables are unset.
# V3_EXCLUDE_FILE drops the external samples it lists (the duplicated libraries identified by the
# sample-provenance screen) and V3_EXT_OUT writes the results elsewhere, leaving the original
# v3_external outputs untouched.
EXCL = os.environ.get('V3_EXCLUDE_FILE', '')
OUT = os.environ.get('V3_EXT_OUT', SRC)

LIN = {'Thyrocyte': ['TG', 'TPO', 'PAX8', 'NKX2-1', 'KRT18', 'KRT8', 'EPCAM', 'CDH1'],
       'Fibroblast': ['COL1A1', 'COL1A2', 'COL3A1', 'DCN', 'LUM', 'PDGFRA'],
       'Pericyte/SMC': ['RGS5', 'ACTA2', 'MYH11', 'PDGFRB', 'NOTCH3'],
       'Myeloid': ['CD68', 'CD14', 'LYZ', 'CSF1R', 'AIF1', 'FCER1G'],
       'T/NK': ['CD3D', 'CD3E', 'CD2', 'NKG7', 'PTPRC'], 'B': ['MS4A1', 'CD79A', 'CD79B', 'CD19'],
       'Plasma': ['MZB1', 'JCHAIN', 'TNFRSF17', 'DERL3'], 'Endothelial': ['PECAM1', 'VWF', 'CDH5', 'CLDN5', 'EMCN'],
       'Osteo/marrow (bone metastasis)': ['HBB', 'HBA1', 'SPP1', 'IBSP', 'RUNX2', 'MPO', 'ELANE']}
OBS = f'{OUT}/external_cells_obs.tsv.gz'

_CACHE = {}




def embed(b, key='hc', res=1.0):
    n = b.obs['sample'].value_counts()                    # as the atlas: samples with < 50 cells pooled
    b.obs['sample'] = b.obs['sample'].astype(str).where(b.obs['sample'].map(n).ge(50), 'pooled_small')
    try: sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor='seurat_v3', layer='counts', batch_key='sample' if b.obs['sample'].nunique() > 1 else None)
    except Exception: sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor='seurat')
    H = b[:, b.var.highly_variable].copy(); sc.pp.scale(H, max_value=10)
    sc.tl.pca(H, n_comps=min(30, H.n_obs - 1), random_state=0)
    Z = H.obsm['X_pca']
    if b.obs['sample'].nunique() > 1:
        Z = np.asarray(harmonypy.run_harmony(Z, b.obs, ['sample'], max_iter_harmony=30, verbose=False).Z_corr)
        Z = Z if Z.shape[0] == b.n_obs else Z.T
    b.obsm['X_h'] = Z
    sc.pp.neighbors(b, use_rep='X_h', n_neighbors=15, random_state=0)
    sc.tl.leiden(b, resolution=res, key_added=key, flavor='igraph', n_iterations=2, random_state=0)


def load_external_cells():
    """Pooled external singlets, normalised, with a compartment per cell.

    The compartment assignment is computed once and cached under OUT, so every compartment-level
    process sees identical labels.
    """
    if 'A' in _CACHE:
        return _CACHE['A']
    os.makedirs(OUT, exist_ok=True)
    ANN = pd.read_csv(f'{SRC}/external_sample_annotation.tsv', sep='\t')
    ANN['key'] = ANN.dataset + '_' + ANN['sample']
    if EXCL:
        drop = set(pd.read_csv(EXCL, sep='\t').iloc[:, 0])
        ANN = ANN[~ANN.key.isin(drop)].reset_index(drop=True)
        print(f'excluded {len(drop)} external samples listed in {os.path.basename(EXCL)}; '
              f'{len(ANN)} samples and {ANN.dataset.nunique()} datasets remain', flush=True)
    ANN['source'] = ANN.dataset.replace({'GSE263784': 'GSE264080'})

    parts = []
    for _, r in ANN.iterrows():
        d = f'{D}/{r.key}'
        fl = pd.read_csv(f'{d}/cell_flags.tsv', sep='\t')
        X = sio.mmread(_mtx(f'{d}/decontx_matrix.mtx')).T.tocsr().astype(np.float32)
        a = ad.AnnData(X, obs=pd.DataFrame(index=open(f'{d}/decontx_barcodes.tsv').read().split()),
                       var=pd.DataFrame(index=open(f'{d}/genes.tsv').read().split('\n')[:X.shape[1]]))
        a.var_names_make_unique()
        for c in ('dataset', 'sample', 'patient', 'tissue', 'condition', 'source'): a.obs[c] = r[c]
        a.obs['sample'] = r.key
        a.obs['contamination'] = fl.set_index('barcode').decontX_contamination.reindex(a.obs_names).values
        parts.append(a)
    A = ad.concat(parts, join='outer', fill_value=0); A.obs_names_make_unique()
    print('external singlets', A.shape, A.obs.dataset.value_counts().to_dict(), flush=True)
    A.layers['counts'] = A.X.copy()
    sc.pp.normalize_total(A, target_sum=1e4); sc.pp.log1p(A)

    if os.path.exists(OBS):       # compartments already assigned: reuse, so every process agrees
        o = pd.read_csv(OBS, sep='\t', index_col=0).reindex(A.obs_names)
        A.obs['gc'] = o.gc.astype(str).values
        A.obs['compartment'] = o.compartment.values
    else:
        embed(A, 'gc', 2.0)
        for k, g in LIN.items():
            sc.tl.score_genes(A, [x for x in g if x in A.var_names],
                              score_name=f'lin_{k}', random_state=0)
        M = A.obs.groupby('gc')[[f'lin_{k}' for k in LIN]].mean()
        A.obs['compartment'] = A.obs.gc.map(M.idxmax(1).str.replace('lin_', '')).astype(str)
        thy = A.obs.compartment == 'Thyrocyte'
        A.obs.loc[thy, 'compartment'] = np.where(A.obs.loc[thy, 'tissue'] == 'normal',
                                                 'Non-malignant thyrocyte', 'Malignant thyrocyte')
        CT = pd.crosstab(A.obs.dataset, A.obs.compartment)
        CT.to_csv(f'{OUT}/table_external_compartments.tsv', sep='\t')
        print(CT.to_string(), flush=True)
        A.obs.to_csv(OBS, sep='\t')

    _CACHE['A'] = A
    return A
