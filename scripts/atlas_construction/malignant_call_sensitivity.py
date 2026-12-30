"""Robustness of the 16 malignant states to how malignant cells were called.

Malignant cells were called mostly on expression (PTC score minus differentiation score), which
could bias discovery of dedifferentiated states.
 (a) CNV-confirmed only: re-cluster the CNV-positive untreated malignant cells and apply the
     replication rule (cluster of >= 20 cells recognised with AUROC >= 0.8); report each state's
     CNV-confirmed share by tissue.
 (b) Distinct from non-malignant thyrocytes: AUROC of each signature for its own cells against
     non-malignant thyrocytes (normal and paratumour, contaminated samples excluded, <= 30,000
     cells), and whether the state is recovered inside them by the same rule, which would place
     the programme in normal thyroid too.
 (c) Calling genes removed: drop the 31 PTC-score and differentiation genes from each signature,
     re-score TCGA, refit the N1/ETE base model (as state_invasion_association), compare.
Output: results/v3_malignant/validation/
"""
import os, sys, json, warnings
import numpy as np, pandas as pd, scanpy as sc, anndata as ad, harmonypy
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.discovery_inputs import load_discovery_inputs, score
OUT = f'{ROOT}/results/v3_malignant/validation'; os.makedirs(OUT, exist_ok=True)
INP = f'{ROOT}/results/v3_fna/inputs'
SS = json.load(open(f'{INP}/state_signatures.json')); SC = json.load(open(f'{INP}/state_compartment.json'))
NM = json.load(open(f'{INP}/state_names.json'))
MAL = [s for s in SS if SC[s] == 'Malignant thyrocyte']
PTC = ['KRT19', 'LGALS3', 'FN1', 'S100A4', 'MET', 'CITED1', 'TIMP1', 'SERPINA1', 'QPCT', 'PROS1', 'LRP4', 'TACSTD2', 'CLDN1', 'SLC34A2', 'FAM20C']
TDSG = ['TG', 'TPO', 'DIO1', 'DIO2', 'TSHR', 'SLC26A4', 'SLC5A5', 'SLC5A8', 'PAX8', 'FOXE1', 'NKX2-1', 'GLIS3', 'DUOX1', 'DUOX2', 'TFF3', 'IYD']
CALL = set(PTC) | set(TDSG)
print(len(MAL), 'malignant states')

cells = pd.read_parquet(f'{ROOT}/results/v3_figures/data/cells.parquet', columns=['state', 'state_comp', 'cnv_pos', 'malignant', 'tissue', 'treated', 'para_contaminated', 'compartment'])


def norm(b):
    b.X = b.layers['counts'].copy(); sc.pp.normalize_total(b, target_sum=1e4); sc.pp.log1p(b)
    return b


def embed(b, res=1.0):
    n = b.obs['sample'].value_counts()
    b.obs['sample'] = b.obs['sample'].astype(str).where(b.obs['sample'].map(n).ge(50), 'pooled_small')
    try: sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor='seurat_v3', layer='counts', batch_key='sample')
    except Exception:              # small subsets: per-sample loess fails -> pooled HVG selection
        sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor='seurat_v3', layer='counts')
    H = b[:, b.var.highly_variable].copy(); sc.pp.scale(H, max_value=10); sc.tl.pca(H, n_comps=30, random_state=0)
    Z = np.asarray(harmonypy.run_harmony(H.obsm['X_pca'], b.obs, ['sample'], max_iter_harmony=30, verbose=False).Z_corr)
    b.obsm['X_h'] = Z if Z.shape[0] == b.n_obs else Z.T
    sc.pp.neighbors(b, use_rep='X_h', n_neighbors=15, random_state=0)
    sc.tl.leiden(b, resolution=res, key_added='hc', flavor='igraph', n_iterations=2, random_state=0)


def recover(b, states):
    out = {}
    for s in states:
        gg = [x for x in SS[s] if x in b.var_names]
        sc.tl.score_genes(b, gg, score_name='sig', random_state=0)
        best = 0.0
        for hc in b.obs.hc.unique():
            y = (b.obs.hc == hc).values
            if 20 <= y.sum() < len(y): best = max(best, roc_auc_score(y, b.obs.sig))
        out[s] = best
    return pd.Series(out)


# ---------------------------------------------------------------- (a) CNV-confirmed malignant cells
M = ad.read_h5ad(f'{ROOT}/data/processed/v3/scrna_malignant_v2.h5ad')
M.obs = M.obs.drop(columns=[c for c in ('state', 'cnv_pos') if c in M.obs.columns]).join(cells[['state', 'cnv_pos']], how='left')
M = M[M.obs.state.isin(MAL)].copy()
share = M.obs.groupby('state').agg(cells=('cnv_pos', 'size'), cnv_confirmed=('cnv_pos', 'sum'))
share['cnv_share'] = share.cnv_confirmed / share.cells
share['cnv_share_primary'] = M.obs[M.obs.tissue == 'primary'].groupby('state').cnv_pos.mean()
share['patients_ge20_cnv_cells'] = M.obs[M.obs.cnv_pos].groupby(['state', 'patient'], observed=True).size().ge(20).groupby('state').sum()
C = norm(M[M.obs.cnv_pos.astype(bool)].copy())
print('CNV-confirmed malignant cells', C.n_obs, C.obs.tissue.value_counts().to_dict(), flush=True)
embed(C)
share['CNV_only_best_AUROC'] = recover(C, MAL)
share['CNV_only_recovered'] = share.CNV_only_best_AUROC >= 0.8
share['CNV_only_cells_in_state'] = C.obs.state.value_counts()
del C

# ---------------------------------------------------------------- (b) vs non-malignant thyrocytes
A = ad.read_h5ad(f'{ROOT}/data/processed/v3/scrna_atlas_v2.h5ad', backed='r')
o = A.obs
nm = (o.compartment.astype(str) == 'Thyrocyte') & (~o.malignant.astype(bool)) & o.tissue.isin(['normal', 'paratumor']) \
     & (~o.para_contaminated.astype(bool))
idx = np.where(nm.values)[0]
if len(idx) > 30000: idx = np.sort(np.random.default_rng(0).choice(idx, 30000, replace=False))
N = A[idx].to_memory(); N = norm(N)
print('non-malignant thyrocytes', N.n_obs, N.obs.tissue.value_counts().to_dict(), flush=True)
Mn = norm(M.copy())
genes = Mn.var_names.intersection(N.var_names)
rows = {}
for s in MAL:
    gg = [x for x in SS[s] if x in genes]
    sc.tl.score_genes(Mn, gg, score_name='sig', random_state=0); sc.tl.score_genes(N, gg, score_name='sig', random_state=0)
    a = Mn.obs.sig[Mn.obs.state == s].values; b = N.obs.sig.values
    rows[s] = roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
share['AUROC_state_vs_nonmalignant_thyrocytes'] = pd.Series(rows)
embed(N)
share['recovered_in_nonmalignant_best_AUROC'] = recover(N, MAL)
share['also_present_in_nonmalignant'] = share.recovered_in_nonmalignant_best_AUROC >= 0.8
del N, Mn, M

# ---------------------------------------------------------------- (c) TCGA association without calling genes
import statsmodels.api as sm
D = load_discovery_inputs()
Et, COV, ENDP_T = D.Et, D.COV, D.ENDP_T
res = {}
for s in MAL:
    full = SS[s]; red = [x for x in full if x not in CALL]
    r = dict(n_genes=len(full), n_calling_genes_removed=len(full) - len(red), removed=', '.join(x for x in full if x in CALL))
    for tag, gl in (('original', full), ('without_calling_genes', red)):
        sv = score(Et, gl)[0]
        for ep in ('N1', 'ETE'):
            d = pd.concat([ENDP_T[ep].rename('y'), (sv / sv.std()).rename('score'), COV], axis=1).dropna()
            f = sm.Logit(d.y, sm.add_constant(d.drop(columns='y'))).fit(disp=0)
            r[f'OR_{ep}_{tag}'] = float(np.exp(f.params['score'])); r[f'p_{ep}_{tag}'] = float(f.pvalues['score'])
    r['r_original_vs_reduced_TCGA'] = float(np.corrcoef(score(Et, full)[0], score(Et, red)[0])[0, 1])
    res[s] = r
share = share.join(pd.DataFrame(res).T)
share.insert(0, 'state_name', [NM.get(s, s) for s in share.index])
share.to_csv(f'{OUT}/table_malignant_validation.tsv', sep='\t')
summ = {'states': len(MAL), 'recovered_CNV_only': int(share.CNV_only_recovered.sum()),
        'median_AUROC_vs_nonmalignant': float(share.AUROC_state_vs_nonmalignant_thyrocytes.median()),
        'min_AUROC_vs_nonmalignant': float(share.AUROC_state_vs_nonmalignant_thyrocytes.min()),
        'also_present_in_nonmalignant': share.index[share.also_present_in_nonmalignant].tolist(),
        'N1_direction_kept_without_calling_genes': int((np.sign(np.log(share.OR_N1_original.astype(float))) == np.sign(np.log(share.OR_N1_without_calling_genes.astype(float)))).sum()),
        'median_r_original_vs_reduced': float(share.r_original_vs_reduced_TCGA.astype(float).median())}
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))
pd.set_option('display.width', 250)
print(share[['state_name', 'cells', 'cnv_share', 'CNV_only_best_AUROC', 'AUROC_state_vs_nonmalignant_thyrocytes', 'recovered_in_nonmalignant_best_AUROC',
             'n_calling_genes_removed', 'OR_N1_original', 'OR_N1_without_calling_genes']].round(3).to_string())
