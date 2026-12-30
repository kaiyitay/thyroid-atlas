"""Normalisation, integration (with quantitative benchmarking) and cell-type annotation.

Normalisation   DecontX counts -> normalize_total (1e4) + log1p (shifted log; Ahlmann-Eltze & Huber 2023)
Features        3,000 HVGs, seurat_v3 on counts with batch_key=sample (variance within each capture), excluding
                MT-, ribosomal, immunoglobulin V/D/J/C, HLA and sex-chromosome genes
Integration     PCA (50) -> Harmony; three embeddings compared with scib-metrics (Luecken et al. 2022, Nat Methods)
                on a stratified subsample: unintegrated PCA, Harmony(sample), Harmony(dataset + sample).
                Labels for bio-conservation come from CELL-LEVEL canonical marker scores (independent of any embedding).
Annotation      Leiden on the chosen embedding; each cluster -> compartment by canonical marker scores (incl. mast);
                immune clusters cross-checked with CellTypist Immune_All_Low (majority voting).
"""
import os, sys, warnings
import numpy as np, pandas as pd, scanpy as sc, harmonypy, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.gene_lists import EXCLUDED_PATTERN, SEX
VER = os.environ.get('ATLAS_VER', 'v3')     # v2 = original 4 datasets; v3 = expanded atlas
ANN = 'sample_annotation.tsv' if VER == 'v2' else 'sample_annotation_v3.tsv'
V2, OUT = f'{ROOT}/data/processed/{VER}', f'{ROOT}/results/{VER}_atlas'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2)

A = sc.read_h5ad(f'{V2}/scrna_qc_v2.h5ad')
if 'counts' not in A.layers: A.layers['counts'] = A.X.copy()     # v3 merge stores DecontX counts in X only
A.X = A.layers['counts'].copy()
sc.pp.normalize_total(A, target_sum=1e4); sc.pp.log1p(A)
bad = A.var_names.str.match(EXCLUDED_PATTERN) | A.var_names.isin(SEX)
sc.pp.highly_variable_genes(A, n_top_genes=3000, flavor='seurat_v3', layer='counts', batch_key='sample', subset=False)
A.var['hvg_use'] = A.var.highly_variable & ~bad
H = A[:, A.var.hvg_use].copy(); sc.pp.scale(H, max_value=10); sc.tl.pca(H, n_comps=50)
A.obsm['X_pca'] = H.obsm['X_pca']; del H


def harm(keys):
    Z = np.asarray(harmonypy.run_harmony(A.obsm['X_pca'], A.obs, keys, max_iter_harmony=30, verbose=False).Z_corr)
    return Z if Z.shape[0] == A.n_obs else Z.T


A.obsm['X_harmony_sample'] = harm(['sample'])
A.obsm['X_harmony_ds_sample'] = harm(['dataset', 'sample'])

# ---------------- cell-level marker labels (embedding-independent) for benchmarking and for annotation
MK = {'Thyrocyte': ['TG', 'TPO', 'PAX8', 'EPCAM', 'KRT18', 'KRT8', 'CDH1'],
      'T/NK': ['CD3E', 'CD3D', 'CD2', 'NKG7', 'GNLY', 'IL7R', 'CD247'],
      'B': ['MS4A1', 'CD79A', 'CD19', 'BANK1', 'CD22'],
      'Plasma': ['JCHAIN', 'MZB1', 'XBP1', 'TNFRSF17', 'DERL3'],
      'Myeloid': ['CD68', 'LYZ', 'CD14', 'C1QA', 'FCGR3A', 'CSF1R', 'AIF1'],
      'Mast': ['TPSAB1', 'TPSB2', 'CPA3', 'KIT', 'MS4A2', 'HDC'],
      'Fibroblast': ['COL1A1', 'COL1A2', 'DCN', 'LUM', 'PDGFRA', 'COL3A1'],
      'Pericyte/SMC': ['RGS5', 'ACTA2', 'MYH11', 'PDGFRB', 'NOTCH3', 'MCAM'],
      'Endothelial': ['PECAM1', 'VWF', 'CLDN5', 'PLVAP', 'CDH5', 'EMCN'],
      'pDC': ['LILRA4', 'CLEC4C', 'IL3RA', 'PTCRA', 'SCT', 'TCF4']}
KEY = {k: 'mk_' + k.replace('/', '_') for k in MK}          # h5ad keys may not contain '/'
for k, g in MK.items():
    sc.tl.score_genes(A, [x for x in g if x in A.var_names], score_name=KEY[k], random_state=0)
S = A.obs[[KEY[k] for k in MK]].values
S_GENES = ['MCM5', 'PCNA', 'TYMS', 'FEN1', 'MCM2', 'MCM4', 'RRM1', 'UNG', 'GINS2', 'MCM6', 'CDCA7', 'DTL', 'PRIM1', 'UHRF1', 'HELLS', 'RFC2', 'RPA2', 'NASP', 'RAD51AP1', 'GMNN', 'WDR76', 'SLBP', 'CCNE2', 'UBR7', 'POLD3', 'MSH2', 'ATAD2', 'RAD51', 'RRM2', 'CDC45', 'CDC6', 'EXO1', 'TIPIN', 'DSCC1', 'BLM', 'CASP8AP2', 'USP1', 'CLSPN', 'POLA1', 'CHAF1B', 'BRIP1', 'E2F8']
G2M_GENES = ['HMGB2', 'CDK1', 'NUSAP1', 'UBE2C', 'BIRC5', 'TPX2', 'TOP2A', 'NDC80', 'CKS2', 'NUF2', 'CKS1B', 'MKI67', 'TMPO', 'CENPF', 'TACC3', 'FAM64A', 'SMC4', 'CCNB2', 'CKAP2L', 'CKAP2', 'AURKB', 'BUB1', 'KIF11', 'ANP32E', 'TUBB4B', 'GTSE1', 'KIF20B', 'HJURP', 'CDCA3', 'HN1', 'CDC20', 'TTK', 'CDC25C', 'KIF2C', 'RANGAP1', 'NCAPD2', 'DLGAP5', 'CDCA2', 'CDCA8', 'ECT2', 'KIF23', 'HMMR', 'AURKA', 'PSRC1', 'ANLN', 'LBR', 'CKAP5', 'CENPE', 'CTCF', 'NEK2', 'G2E3', 'GAS2L3', 'CBX5', 'CENPA']
sc.tl.score_genes_cell_cycle(A, s_genes=[g for g in S_GENES if g in A.var_names], g2m_genes=[g for g in G2M_GENES if g in A.var_names], random_state=0)   # Tirosh et al. 2016 lists
top2 = np.sort(S, 1)[:, -2:]
A.obs['marker_label_cell'] = np.where(top2[:, 1] - top2[:, 0] > 0.1, np.array(list(MK))[S.argmax(1)], 'ambiguous')

# ---------------- integration benchmark (scib-metrics)
from scib_metrics.benchmark import Benchmarker, BioConservation, BatchCorrection
lab_ok = A.obs.marker_label_cell != 'ambiguous'
idx = A.obs[lab_ok].groupby(['dataset', 'marker_label_cell'], observed=True, group_keys=False).apply(
    lambda d: d.sample(min(len(d), 2500), random_state=1)).index
B = A[idx].copy()
if os.path.exists(f'{OUT}/table_integration_benchmark.tsv'):
    res = pd.read_csv(f'{OUT}/table_integration_benchmark.tsv', sep='\t', index_col=0); print('benchmark cached'); bm = None
else:
  bm = Benchmarker(B, batch_key='dataset', label_key='marker_label_cell',
                 embedding_obsm_keys=['X_pca', 'X_harmony_sample', 'X_harmony_ds_sample'],
                 bio_conservation_metrics=BioConservation(), batch_correction_metrics=BatchCorrection(), n_jobs=8)
  bm.benchmark()
  res = bm.get_results(min_max_scale=False)
  res.to_csv(f'{OUT}/table_integration_benchmark.tsv', sep='\t'); print(res.T.to_string())
  bm.plot_results_table(min_max_scale=False, save_dir=OUT)
emb = res.drop('Metric Type', errors='ignore')['Total'].astype(float).idxmax()
print('chosen embedding:', emb)
A.uns['integration'] = dict(chosen=emb, n_cells_benchmark=int(B.n_obs))
del B

# ---------------- clustering and annotation
sc.pp.neighbors(A, use_rep=emb, n_neighbors=20, random_state=0)
sc.tl.umap(A, random_state=0)
for res_ in [0.5, 1.0, 2.0]:
    sc.tl.leiden(A, resolution=res_, key_added=f'leiden_{res_}', flavor='igraph', n_iterations=2, random_state=0)
cl = A.obs.groupby('leiden_2.0', observed=True)[[KEY[k] for k in MK]].mean()
z = (cl - cl.mean()) / cl.std()
inv = {v: k for k, v in KEY.items()}
lab = cl.idxmax(1).map(inv)
frac = pd.crosstab(A.obs['leiden_2.0'], A.obs.marker_label_cell, normalize='index')
annot = pd.DataFrame({'compartment': lab, 'n_cells': A.obs['leiden_2.0'].value_counts().reindex(cl.index),
                      'agree_cell_level': [frac.loc[c, l] if l in frac.columns else 0 for c, l in lab.items()],
                      'second_best': cl.apply(lambda r: inv[r.sort_values().index[-2]], axis=1),
                      'G2M_frac': A.obs.groupby('leiden_2.0', observed=True).phase.apply(lambda x: (x == 'G2M').mean()).reindex(cl.index),
                      'margin': cl.apply(lambda r: r.sort_values().iloc[-1] - r.sort_values().iloc[-2], axis=1)})
# clusters with weak or mixed identity are flagged rather than forced
annot['flag'] = np.where((annot.agree_cell_level < 0.5) | (annot.margin < 0.15), 'mixed/low-confidence', '')
A.obs['compartment'] = A.obs['leiden_2.0'].map(annot.compartment).astype(str)
A.obs['compartment_flag'] = A.obs['leiden_2.0'].map(annot.flag).astype(str)
# mixed clusters (e.g. proliferating mixtures, tiny ambiguous clusters): fall back to each cell's own confident
# marker label; cells without one are 'Unresolved' and excluded from state analyses
mixed = A.obs.compartment_flag == 'mixed/low-confidence'
A.obs.loc[mixed, 'compartment'] = A.obs.loc[mixed, 'marker_label_cell'].astype(str).replace({'ambiguous': 'Unresolved'}).values
A.obs.loc[mixed & (A.obs.compartment != 'Unresolved'), 'compartment_flag'] = 'cell-level label (mixed cluster)'
A.obs.loc[A.obs.compartment == 'Unresolved', 'compartment_flag'] = 'mixed/low-confidence'

# CellTypist cross-check on immune cells
import celltypist
from celltypist import models
models.download_models(model=['Immune_All_Low.pkl'], force_update=False)
imm = A.obs.compartment.isin(['T/NK', 'B', 'Plasma', 'Myeloid', 'Mast', 'pDC'])
I = A[imm].copy()
pred = celltypist.annotate(I, model='Immune_All_Low.pkl', majority_voting=True, over_clustering=I.obs['leiden_2.0'].astype(str))
A.obs['celltypist_immune'] = 'NA'; A.obs.loc[I.obs_names, 'celltypist_immune'] = pred.predicted_labels['majority_voting'].astype(str).values
A.obs['celltypist_immune'] = A.obs['celltypist_immune'].astype('category')
ct = pd.crosstab(A.obs.loc[imm, 'compartment'], A.obs.loc[imm, 'celltypist_immune'])
ct.to_csv(f'{OUT}/table_celltypist_vs_marker.tsv', sep='\t')
ctab = pd.crosstab(A.obs['leiden_2.0'], A.obs.celltypist_immune).drop(columns='NA', errors='ignore')
annot = annot.join(ctab.idxmax(1).astype(str).where(ctab.sum(1) > 0.5 * annot.n_cells.reindex(ctab.index), '').rename('celltypist_top'))
annot.to_csv(f'{OUT}/table_cluster_annotation.tsv', sep='\t'); print(annot.to_string())
del I

# figures
fig, axes = plt.subplots(1, 4, figsize=(26, 6))
for ax, c in zip(axes, ['compartment', 'dataset', 'tissue', 'phase']):
    sc.pl.umap(A, color=c, ax=ax, show=False, legend_fontsize=7, frameon=False, title=c)
fig.tight_layout(); fig.savefig(f'{OUT}/figA1_umap.png', dpi=150); plt.close(fig)
sc.pl.dotplot(A, {k: v[:5] for k, v in MK.items()}, groupby='compartment', standard_scale='var', show=False)
plt.savefig(f'{OUT}/figA2_marker_dotplot.png', dpi=150, bbox_inches='tight'); plt.close()
A.write_h5ad(f'{V2}/scrna_atlas_v2.h5ad', compression='gzip')
print(A.obs.compartment.value_counts())
print(pd.crosstab(A.obs.dataset, A.obs.compartment, normalize='index').round(3))
