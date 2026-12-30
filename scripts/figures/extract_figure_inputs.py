"""Extract light-weight inputs for publication figures from the v3 atlas (run once; heavy).

Writes results/v3_figures/data/:
  cells.parquet           per-cell obs (dataset, patient, tissue, condition, compartment, malignant, state,
                          QC, CNV) + global UMAP + compartment-specific UMAP (umapc_1/2)
  dot_<group>.parquet     per group: mean log-expression and fraction expressing, for marker genes
                          (groups: compartment, state)
  cnv_example_<pid>.npz   inferCNV matrix sample for one example patient (if present in uns)
Compartment UMAPs re-use the state-discovery embedding (HVG -> PCA -> Harmony on sample) from derive_cell_states.
"""
import os, sys, json, warnings
import numpy as np, pandas as pd, scanpy as sc, harmonypy
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.gene_lists import EXCLUDED_PATTERN, SEX, STRESS
V3, OUT = f'{ROOT}/data/processed/v3', f'{ROOT}/results/v3_figures/data'
os.makedirs(OUT, exist_ok=True)

A = sc.read_h5ad(f'{V3}/scrna_atlas_v2.h5ad')
lab = pd.read_csv(f'{V3}/state_labels_v2.tsv.gz', sep='\t', index_col=0)
A.obs['state'] = lab.state_v2.reindex(A.obs_names).astype(str).replace('nan', '')
A.obs['stress_score'] = lab.stress_score.reindex(A.obs_names)
ann = pd.read_csv(f'{ROOT}/data/raw/annotations/sample_annotation_v3.tsv', sep='\t')
print(A)

keep = ['dataset', 'sample', 'patient', 'tissue', 'condition', 'subtype', 'N_binary', 'platform', 'enrichment', 'treated',
        'pooled', 'compartment', 'compartment_flag', 'malignant', 'cnv_score', 'cnv_corr', 'cnv_pos', 'cnv_ref_p99',
        'para_contaminated', 'n_genes', 'total_counts', 'pct_mt', 'pct_ribo', 'decontX_contamination', 'dbl_score',
        'phase', 'TDS_score', 'PTC_score', 'state', 'stress_score', 'leiden_2.0']
O = A.obs[[c for c in keep if c in A.obs]].copy()
# tissue is re-read from the sample annotation rather than taken from the stored object. The two
# agreed until GSE313389 patient P1 was corrected on 29 December 2026: the atlas was built with
# G313389_1A as the primary and 1B as the node, following the A/B order that holds for the other
# four patients of that series, while GEO's own sample titles give 1A as the lymph node and 1B as
# the tumour. The submitter's labels are authoritative, so the annotation is the one source of the
# tissue of origin and this line keeps the figures from inheriting the superseded assignment.
_tis = ann.set_index('sample').tissue
_moved = O['sample'].astype(str).map(_tis).fillna(O.tissue.astype(str))
_diff = sorted(set(O.loc[_moved.values != O.tissue.astype(str).values, 'sample'].astype(str)))
if _diff: print('tissue re-read from the annotation for:', _diff)
O['tissue'] = _moved.values
O['umap_1'], O['umap_2'] = A.obsm['X_umap'][:, 0], A.obsm['X_umap'][:, 1]
O['state_comp'] = O.state.str.rsplit('_', n=1).str[0].where(O.state != '', '')
O['umapc_1'] = np.nan; O['umapc_2'] = np.nan

BADG = (A.var_names.str.match(EXCLUDED_PATTERN)
        | A.var_names.isin(SEX) | A.var_names.isin(STRESS))


def embed(a, n_hvg=2000, npc=30):
    vc = a.obs['sample'].astype(str).value_counts()
    a.obs['hvg_batch'] = a.obs['sample'].astype(str).where(a.obs['sample'].astype(str).map(vc) >= 50, 'pooled_small').astype('category')
    try:
        sc.pp.highly_variable_genes(a, n_top_genes=n_hvg, flavor='seurat_v3', layer='counts', batch_key='hvg_batch', subset=False)
    except ValueError:
        sc.pp.highly_variable_genes(a, n_top_genes=n_hvg, flavor='seurat', batch_key='hvg_batch', subset=False)
    h = a.var.highly_variable & ~a.var_names.isin(A.var_names[BADG])
    H = a[:, h].copy(); sc.pp.scale(H, max_value=10); sc.tl.pca(H, n_comps=npc, random_state=0)
    Z = np.asarray(harmonypy.run_harmony(H.obsm['X_pca'], a.obs, ['sample'], max_iter_harmony=30, verbose=False).Z_corr)
    return Z if Z.shape[0] == a.n_obs else Z.T


M = sc.read_h5ad(f'{V3}/scrna_malignant_v2.h5ad', backed='r')
O.loc[M.obs_names, 'umapc_1'] = M.obsm['X_umap'][:, 0]; O.loc[M.obs_names, 'umapc_2'] = M.obsm['X_umap'][:, 1]
del M
for comp in ['Stroma', 'Myeloid', 'Endothelial', 'TNK', 'B', 'Malignant_ATC']:
    idx = O.index[O.state_comp == comp]
    a = A[idx].copy()
    print(comp, a.n_obs, flush=True)
    a.obsm['X_c'] = embed(a)
    sc.pp.neighbors(a, use_rep='X_c', n_neighbors=15, random_state=0); sc.tl.umap(a, random_state=0)
    O.loc[idx, 'umapc_1'], O.loc[idx, 'umapc_2'] = a.obsm['X_umap'][:, 0], a.obsm['X_umap'][:, 1]
    del a
O.to_parquet(f'{OUT}/cells.parquet')

# ---------------------------------------------------------------- dot-plot statistics
mk = json.load(open(f'{ROOT}/results/v3_states/state_markers_v2.json'))
CANON = ['TG', 'TPO', 'PAX8', 'KRT18', 'EPCAM', 'PTPRC', 'CD3D', 'CD3E', 'CD8A', 'CD4', 'FOXP3', 'NKG7', 'GNLY', 'MS4A1', 'CD79A',
         'MZB1', 'JCHAIN', 'CD68', 'CD14', 'LYZ', 'FCGR3A', 'CD1C', 'CLEC9A', 'LAMP3', 'LILRA4', 'TPSAB1', 'KIT', 'COL1A1', 'DCN',
         'LUM', 'PDGFRA', 'RGS5', 'ACTA2', 'MYH11', 'PECAM1', 'VWF', 'PLVAP', 'ACKR1', 'PROX1', 'CCL21', 'MKI67', 'TOP2A',
         'KRT19', 'FN1', 'LGALS3', 'S100A4', 'CITED1', 'TFF3', 'DIO1', 'SLC5A5', 'CXCL13', 'PDCD1', 'HAVCR2', 'GZMK', 'GZMB',
         'SPP1', 'C1QA', 'FOLR2', 'S100A8', 'FAP', 'POSTN', 'MMP11', 'CCN2', 'IL7R', 'CCR7', 'SELL', 'TCF7']
genes = list(dict.fromkeys([g for v in mk.values() for g in v[:6]] + CANON))
genes = [g for g in genes if g in A.var_names]
X = A[:, genes].X
X = X.toarray() if hasattr(X, 'toarray') else np.asarray(X)
E = pd.DataFrame(X, index=A.obs_names, columns=genes)
for grp in ['compartment', 'state']:
    gcol = O[grp].astype(str)
    gcol = gcol[gcol != '']
    Eg = E.loc[gcol.index]
    mean = Eg.groupby(gcol.values).mean(); frac = (Eg > 0).groupby(gcol.values).mean()
    pd.concat({'mean': mean, 'frac': frac}).to_parquet(f'{OUT}/dot_{grp}.parquet')
print('genes', len(genes))
print('done', OUT)
