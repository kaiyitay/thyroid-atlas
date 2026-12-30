"""Cell-by-cell capture of the atlas immune states in thyroid fine-needle aspirates.

Data      GSE218743 (Lechner et al.): scRNA-seq of CD45+ cells from thyroid FNA biopsies (checkpoint-inhibitor
          thyroiditis, Hashimoto thyroiditis, controls). Immune cells only and NOT cancer, so a missing state can be
          disease biology (e.g. tumour-specific states) as well as a sampling limit; a FOUND state shows that the
          needle can capture it.
Method    1. lineage per cell from canonical markers (T/NK, myeloid, B, plasma, pDC)
          2. within each lineage: HVGs, PCA, Harmony on sample, Leiden (resolution 1.0)
          3. for every robust/provisional atlas state of that lineage: score its signature (top-25 markers, stress
             genes excluded); the state is CAPTURED if one FNA cluster (>= 20 cells) is recognised with AUROC >= 0.8
             (cluster vs rest of the lineage) - the same rule used for leave-one-dataset-out replication in step 4
          4. share of lineage cells whose best-scoring atlas state is that state (descriptive), by condition
"""
import os, json, warnings
import numpy as np, pandas as pd, scanpy as sc, anndata as ad, harmonypy
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
D = f'{ROOT}/data/raw/GSE218743/suppl'
I, OUT = f'{ROOT}/results/v3_fna/inputs', f'{ROOT}/results/v3_fna/scfna_capture'
os.makedirs(OUT, exist_ok=True)

meta = pd.read_csv(f'{D}/GSE218743_irae_ht_integrated_metadata.csv.gz', index_col=0)
X = pd.read_csv(f'{D}/GSE218743_irae_ht_integrated_counts.csv.gz', index_col=0)
X.columns = X.columns.str.replace('.', '-', regex=False)
meta.index = meta.index.str.replace('.', '-', regex=False)
X = X[meta.index]
a = ad.AnnData(csr_matrix(X.T.values.astype(np.float32)), obs=meta, var=pd.DataFrame(index=X.index))
del X
print('GSE218743', a.shape, a.obs.condition.value_counts().to_dict(), 'samples', a.obs['sample'].nunique())
a.layers['counts'] = a.X.copy()
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)

LIN = {'T/NK': ['CD3E', 'CD3D', 'CD2', 'NKG7', 'GNLY', 'KLRD1'], 'Myeloid': ['LYZ', 'CD14', 'FCGR3A', 'CD68', 'CST3', 'FCER1A'],
       'B': ['MS4A1', 'CD79A', 'CD19', 'BANK1'], 'Plasma': ['JCHAIN', 'MZB1', 'IGHG1', 'XBP1'], 'pDC': ['LILRA4', 'CLEC4C', 'IL3RA']}
for k, g in LIN.items(): sc.tl.score_genes(a, [x for x in g if x in a.var_names], score_name=f'lin_{k}', random_state=0)
L = a.obs[[f'lin_{k}' for k in LIN]]
a.obs['lineage'] = np.where(L.max(1) > 0.2, L.idxmax(1).str.replace('lin_', ''), 'unassigned')
print(a.obs.lineage.value_counts().to_dict())

SS = json.load(open(f'{I}/state_signatures.json')); SC = json.load(open(f'{I}/state_compartment.json'))
NAMES = json.load(open(f'{I}/state_names.json')); TIER = json.load(open(f'{I}/state_tier.json'))
rows, share_rows = [], []
for lin in ['T/NK', 'Myeloid', 'B', 'Plasma', 'pDC']:
    states = [s for s in SS if SC[s] == lin]
    b = a[a.obs.lineage == lin].copy()
    if not states or b.n_obs < 100: print('skip', lin, b.n_obs, len(states)); continue
    try: sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor='seurat_v3', layer='counts', batch_key='sample')
    except Exception: sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor='seurat')
    H = b[:, b.var.highly_variable].copy(); sc.pp.scale(H, max_value=10); sc.tl.pca(H, n_comps=min(30, H.n_obs - 1), random_state=0)
    Z = np.asarray(harmonypy.run_harmony(H.obsm['X_pca'], b.obs, ['sample'], max_iter_harmony=30, verbose=False).Z_corr)
    b.obsm['X_h'] = Z if Z.shape[0] == b.n_obs else Z.T
    sc.pp.neighbors(b, use_rep='X_h', n_neighbors=15, random_state=0)
    sc.tl.leiden(b, resolution=1.0, key_added='hc', flavor='igraph', n_iterations=2, random_state=0)
    sig = pd.DataFrame(index=b.obs_names)
    for s in states:
        gg = [x for x in SS[s] if x in b.var_names]
        if len(gg) < 5: rows.append(dict(state=s, name=NAMES[s], lineage=lin, n_genes=len(gg), captured=np.nan)); continue
        sc.tl.score_genes(b, gg, score_name='sig', random_state=0); sig[s] = b.obs.sig.values
        best, bc = 0, None
        for hc in b.obs.hc.unique():
            y = (b.obs.hc == hc).values
            if y.sum() < 20 or y.all(): continue
            au = roc_auc_score(y, b.obs.sig)
            if au > best: best, bc = au, hc
        rows.append(dict(state=s, name=NAMES[s], tier=TIER[s], lineage=lin, n_genes=len(gg), best_AUROC=round(best, 3),
                         best_cluster_cells=int((b.obs.hc == bc).sum()) if bc is not None else 0, captured=best >= 0.8))
    # descriptive share: best-scoring state per cell (signature scores z-scored across cells first)
    if sig.shape[1]:
        zs = (sig - sig.mean()) / sig.std()
        best_state = zs.idxmax(1)
        for cond, d in b.obs.groupby('condition'):
            vc = best_state[d.index].value_counts(normalize=True)
            for s in sig.columns: share_rows.append(dict(state=s, lineage=lin, condition=cond, share=round(vc.get(s, 0.0), 4)))
    print(lin, b.n_obs, 'cells,', b.obs.hc.nunique(), 'FNA clusters,', len(states), 'atlas states', flush=True)
R = pd.DataFrame(rows)
SH = pd.DataFrame(share_rows).pivot_table(index='state', columns='condition', values='share').add_prefix('share_')
R = R.set_index('state').join(SH).reset_index()
R.to_csv(f'{OUT}/table_scfna_state_capture.tsv', sep='\t', index=False)
print(R.drop(columns='state').to_string(index=False))
print('captured by lineage\n', R.groupby('lineage').captured.agg(['sum', 'count']))
