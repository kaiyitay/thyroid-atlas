"""Integration assessment: retention of tumour-versus-normal biology, and the origin of each state.

Check 1  Separability of malignant thyrocytes (tumour samples) vs paratumour/normal thyrocytes, per patient with both,
         in the uncorrected PCA and in the Harmony-corrected embedding used for clustering. 5-fold cross-validated
         logistic regression on the first 30 dimensions -> AUROC. If correction removed tumour-vs-normal signal,
         AUROC would drop materially in the corrected embedding.
         Also reported: kNN purity (share of each cell's 20 nearest neighbours with the same label).
Check 2  For every v2 state: share of its cells from each tissue type, enrichment relative to the compartment's
         overall tissue mix (observed/expected), and number of patients contributing per tissue.
"""
import os, warnings
import numpy as np, pandas as pd, anndata as ad
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
VER = os.environ.get('ATLAS_VER', 'v3')     # v2 = original 4 datasets; v3 = expanded atlas
ANN = 'sample_annotation.tsv' if VER == 'v2' else 'sample_annotation_v3.tsv'
V2, OUT = f'{ROOT}/data/processed/{VER}', f'{ROOT}/results/{VER}_states'
A = ad.read_h5ad(f'{V2}/scrna_atlas_v2.h5ad', backed='r')
obs = A.obs[['dataset', 'patient', 'tissue', 'compartment', 'malignant'] + (['condition'] if 'condition' in A.obs else [])].copy()
EMB = {'uncorrected PCA': np.asarray(A.obsm['X_pca'])[:, :30], 'Harmony (sample), used for clustering': np.asarray(A.obsm['X_harmony_sample'])[:, :30]}

# ---------- check 1
thy = obs.compartment.astype(str).eq('Thyrocyte')
clean_para = ~A.obs.para_contaminated.astype(bool).values if 'para_contaminated' in A.obs else np.ones(len(obs), bool)
grp = np.where(thy & obs.malignant, 'malignant', np.where(thy & obs.tissue.isin(['paratumor', 'normal']) & clean_para, 'paratumour', ''))
obs['grp'] = grp
rows = []
rng = np.random.default_rng(6)
for p, d in obs[obs.grp != ''].groupby('patient', observed=True):
    n = d.grp.value_counts()
    if n.get('malignant', 0) < 50 or n.get('paratumour', 0) < 50: continue
    keep = np.concatenate([rng.choice(np.where(d.grp == g)[0], min(n[g], 3000), replace=False) for g in ['malignant', 'paratumour']])
    d = d.iloc[keep]; ii = obs.index.get_indexer(d.index); y = (d.grp == 'malignant').values
    r = dict(patient=p, dataset=d.dataset.iloc[0], n_malignant=int(y.sum()), n_paratumour=int((~y).sum()))
    for name, E in EMB.items():
        X = E[ii]
        pr = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')[:, 1]
        nn = NearestNeighbors(n_neighbors=21).fit(X).kneighbors(X, return_distance=False)[:, 1:]
        r[f'AUROC | {name}'] = round(roc_auc_score(y, pr), 3)
        r[f'kNN purity | {name}'] = round(float((y[nn] == y[:, None]).mean()), 3)
    rows.append(r)
C1 = pd.DataFrame(rows)
C1.to_csv(f'{OUT}/check1_tumour_vs_paratumour_separation.tsv', sep='\t', index=False)
pd.set_option('display.width', 250)
print('CHECK 1: malignant vs paratumour thyrocytes, per patient'); print(C1.to_string(index=False))
print(C1.filter(like='|').median().round(3))

# ---------- check 2
lab = pd.read_csv(f'{V2}/state_labels_v2.tsv.gz', sep='\t', index_col=0)['state_v2']
o = obs.loc[lab.index].assign(state=lab.values)
o['comp'] = o.state.str.split('_').str[0]
o['tissue_grp'] = o.tissue.astype(str).replace({'normal': 'paratumor'})
share = pd.crosstab(o.state, o.tissue_grp, normalize='index')
expct = pd.crosstab(o.comp, o.tissue_grp, normalize='index')
enr = share / expct.loc[share.index.str.split('_').str[0]].values
npat = o.groupby(['state', 'tissue_grp'], observed=True).patient.nunique().unstack(fill_value=0)
C2 = share.round(3).add_prefix('share_').join(enr.round(2).add_prefix('enrich_')).join(npat.add_prefix('n_patients_'))
C2.insert(0, 'n_cells', o.state.value_counts().reindex(C2.index))
C2['tissue_specific'] = np.where(enr.max(1) >= 2, enr.idxmax(1) + '-enriched', 'shared')
if 'condition' in o:
    C2 = C2.join(pd.crosstab(o.state, o.condition.astype(str), normalize='index').round(3).add_prefix('cond_'))
C2.to_csv(f'{OUT}/check2_state_tissue_composition.tsv', sep='\t')
print('\nCHECK 2: tissue composition per state'); print(C2.to_string())
print(C2.tissue_specific.value_counts())
