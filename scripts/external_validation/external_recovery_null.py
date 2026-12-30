"""Null for the external replication rule: best-cluster AUROC of random 25-gene sets.

Per compartment, pooled external cells (as external_state_recovery: same loading, compartments and
clustering, capped at 30,000 cells), 100 random 25-gene sets drawn from genes detected in >= 5% of
the compartment's cells, scored by the same rule as external_state_recovery - a set counts as
recovered if some cluster of >= 20 cells reaches AUROC >= 0.8 against the rest of the compartment.

Usage: python external_recovery_null.py <compartment>  (one compartment per process; summary with
no argument)
"""
import os, sys, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.external_cohort import load_external_cells, embed
OUT = f'{ROOT}/results/v3_external'
if len(sys.argv) == 1:
    N = pd.concat([pd.read_csv(f, sep='\t') for f in sorted(glob.glob(f'{OUT}/null_parts/*.tsv'))])
    S = N.groupby('compartment').agg(random_sets=('best_AUROC', 'size'), median_best_AUROC=('best_AUROC', 'median'),
                                     fraction_passing_08=('best_AUROC', lambda x: (x >= 0.8).mean())).reset_index()
    S.to_csv(f'{OUT}/table_external_null.tsv', sep='\t', index=False); print(S.to_string(index=False)); sys.exit(0)
comp = sys.argv[1]
A = load_external_cells()
import scanpy as sc
from sklearn.metrics import roc_auc_score
b = A[A.obs.compartment == comp]
if b.n_obs > 30000: b = b[np.random.default_rng(0).choice(b.n_obs, 30000, replace=False)]
b = b.copy(); embed(b)
det = np.asarray((b.layers['counts'] > 0).mean(0)).ravel()
pool = np.array(b.var_names[det >= 0.05])
rng = np.random.default_rng(1); rows = []
for i in range(100):
    gg = list(rng.choice(pool, 25, replace=False))
    sc.tl.score_genes(b, gg, score_name='sig', random_state=0)
    best = 0.0
    for hc in b.obs.hc.unique():
        y = (b.obs.hc == hc).values
        if y.sum() < 20 or y.all(): continue
        best = max(best, roc_auc_score(y, b.obs.sig))
    rows.append(dict(compartment=comp, set=i, best_AUROC=round(best, 3)))
os.makedirs(f'{OUT}/null_parts', exist_ok=True)
pd.DataFrame(rows).to_csv(f"{OUT}/null_parts/{comp.replace('/', '_')}.tsv", sep='\t', index=False)
print(comp, b.n_obs, 'cells; random sets passing 0.8:', np.mean([r['best_AUROC'] >= 0.8 for r in rows]))
