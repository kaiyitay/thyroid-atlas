"""Benchmark atlas states against pan-cancer malignant meta-programmes (Gavish et al., Nature 2023).

The 41 cancer meta-programmes (MPs; Supplementary Table MOESM6, sheet 'Cancer MPs', 50 genes each) are scored in
TCGA-THCA with the same scoring as the atlas states. Outputs (results/v3_invasion/added_value/gavish/):
  table_gavish_mp_association.tsv  base-model OR per SD for N1 and ETE, BH FDR across the 41 MPs
  table_states_vs_gavish.tsv       per state: best-correlated MP; LRT of adding the state to covariates + top 10 PCs
                                   of the 41 MP scores (BH FDR across 103 states)
  summary.json
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.discovery_inputs import load_discovery_inputs, score
D = load_discovery_inputs()
Et, COV, ENDP_T, S_t, SIG, KIND = D.Et, D.COV, D.ENDP_T, D.S_t, D.SIG, D.KIND
OUT = f'{ROOT}/results/v3_invasion/added_value/gavish'; os.makedirs(OUT, exist_ok=True)
states = [k for k in SIG if KIND[k] == 'state']

MPx = pd.read_excel(f'{ROOT}/data/raw/Gavish2023_MPs/41586_2023_6130_MOESM6_ESM.xlsx', sheet_name='Cancer MPs')
MP = {c.strip(): [x for x in MPx[c].dropna().astype(str)] for c in MPx.columns}
G = pd.DataFrame({k: score(Et, v)[0] for k, v in MP.items()})
cover = {k: len([x for x in v if x in Et.columns]) for k, v in MP.items()}


def fit(y, X):
    d = pd.concat([y.rename('y'), X], axis=1).dropna()
    return sm.Logit(d.y, sm.add_constant(d.drop(columns='y'))).fit(disp=0, maxiter=300), d


rows = []
for ep in ['N1', 'ETE']:
    for k in G:
        x = (G[k] / G[k].std()).rename('x')
        f, d = fit(ENDP_T[ep], pd.concat([COV, x], axis=1))
        rows.append(dict(meta_programme=k, endpoint=ep, genes_found=cover[k], n=len(d), OR=np.exp(f.params['x']), p=f.pvalues['x']))
A = pd.DataFrame(rows)
for ep, d in A.groupby('endpoint'): A.loc[d.index, 'FDR'] = multipletests(d.p, method='fdr_bh')[1]
A.to_csv(f'{OUT}/table_gavish_mp_association.tsv', sep='\t', index=False)

Zg = (G - G.mean()) / G.std(); ok = Zg.dropna().index
U = np.linalg.svd(Zg.loc[ok].values, full_matrices=False)[0]
PC = pd.DataFrame(U[:, :10], index=ok, columns=[f'gPC{i}' for i in range(10)])
C = pd.concat([S_t[states], G], axis=1).corr().loc[states, list(G.columns)]
rows = []
for k in states:
    r = dict(state=k, best_MP=C.loc[k].idxmax(), r_best_MP=C.loc[k].max())
    for ep in ['N1', 'ETE']:
        f0, d0 = fit(ENDP_T[ep], pd.concat([COV, PC], axis=1))
        f1, _ = fit(ENDP_T[ep], pd.concat([COV, PC, (S_t[k] / S_t[k].std()).rename('x')], axis=1).loc[d0.index])
        r[f'p_beyond_MPs_{ep}'] = stats.chi2.sf(2 * (f1.llf - f0.llf), 1)
    rows.append(r)
B = pd.DataFrame(rows)
for ep in ['N1', 'ETE']: B[f'FDR_beyond_MPs_{ep}'] = multipletests(B[f'p_beyond_MPs_{ep}'], method='fdr_bh')[1]
B.to_csv(f'{OUT}/table_states_vs_gavish.tsv', sep='\t', index=False)

summ = dict(n_MPs=G.shape[1], median_genes_found=int(np.median(list(cover.values()))),
            MPs_FDR05_N1=int((A[A.endpoint == 'N1'].FDR < 0.05).sum()), MPs_FDR05_ETE=int((A[A.endpoint == 'ETE'].FDR < 0.05).sum()),
            states_beyond_MPs_N1=int((B.FDR_beyond_MPs_N1 < 0.05).sum()), states_beyond_MPs_ETE=int((B.FDR_beyond_MPs_ETE < 0.05).sum()),
            malignant_states_median_r_best_MP=float(B[B.state.str.startswith('Malignant')].r_best_MP.median()))
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))
print(A[A.FDR < 0.05].sort_values(['endpoint', 'p']).round(4).to_string())
print(B[B.state.str.startswith('Malignant')].round(3).to_string())
