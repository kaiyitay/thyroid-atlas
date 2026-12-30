"""External single-cell cohort, step b: recovery of the 103 atlas states in independent datasets.

Input   singlets after external_cohort_qc (QC) and doublets_and_ambient_rn (scDblFinder; DecontX-corrected counts).
Method  1. pooled external cells: HVGs, PCA, Harmony on sample, Leiden (res 1.0); each cluster assigned to the
           compartment whose lineage-marker score is highest (same marker lists as state_invasion_association; thyrocytes split into
           "Malignant thyrocyte" in tumour/metastasis samples and "Non-malignant thyrocyte" in normal donors).
        2. per compartment, per source (one source = one study; GSE264080 and GSE263784 pooled as one tumour
           source) with >= 200 compartment cells, and for all sources pooled: HVGs, PCA, Harmony on sample (if
           > 1 sample; samples with < 50 cells pooled, as in the atlas), Leiden (res 1.0). Pools above 30,000 cells are randomly subsampled to 30,000.
        3. a state REPLICATES in a source if one cluster (>= 20 cells) is recognised by the state's signature
           (top-25 markers) with AUROC >= 0.8, cluster vs rest of the compartment: the same rule as the atlas's
           leave-one-dataset-out replication (Table S5a) and the single-cell FNA capture (Table S13).
        Malignant states are tested only in thyrocytes of tumour and metastasis samples.
Output  results/v3_external/
"""
import os, sys, glob, json
import numpy as np, pandas as pd, scanpy as sc
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.external_cohort import load_external_cells, embed, INP, OUT

A = load_external_cells()

SS = json.load(open(f'{INP}/state_signatures.json')); SC = json.load(open(f'{INP}/state_compartment.json'))
NM = json.load(open(f'{INP}/state_names.json'))
rows = []
ONLY = sys.argv[1:]
for comp in sorted(set(SC.values())):
    if ONLY and comp not in ONLY: continue
    PF = f"{OUT}/parts/{comp.replace('/', '_')}.tsv"
    if not ONLY and os.path.exists(PF): continue
    rows = []
    states = [s for s in SS if SC[s] == comp]
    B = A[A.obs.compartment == comp]
    for src in ['all external'] + sorted(B.obs.source.unique()):
        b = (B if src == 'all external' else B[B.obs.source == src])
        if b.n_obs > 30000:      # cap for memory: random 30,000 cells
            b = b[np.random.default_rng(0).choice(b.n_obs, 30000, replace=False)]
        b = b.copy()
        if b.n_obs < 200:
            if src != 'all external' or b.n_obs == 0: continue
        embed(b)
        for s in states:
            gg = [x for x in SS[s] if x in b.var_names]
            if len(gg) < 5: rows.append(dict(state=s, compartment=comp, source=src, cells=b.n_obs, n_genes=len(gg))); continue
            sc.tl.score_genes(b, gg, score_name='sig', random_state=0)
            best, bc = 0.0, None
            for hc in b.obs.hc.unique():
                y = (b.obs.hc == hc).values
                if y.sum() < 20 or y.all(): continue
                au = roc_auc_score(y, b.obs.sig)
                if au > best: best, bc = au, hc
            rows.append(dict(state=s, compartment=comp, source=src, cells=b.n_obs, n_genes=len(gg), best_AUROC=round(best, 3),
                             best_cluster_cells=int((b.obs.hc == bc).sum()) if bc is not None else 0, replicated=best >= 0.8))
        print(comp, src, b.n_obs, 'cells', b.obs.hc.nunique(), 'clusters', flush=True)
        os.makedirs(f'{OUT}/parts', exist_ok=True); pd.DataFrame(rows).to_csv(PF, sep='\t', index=False)
        del b; import gc; gc.collect()
if ONLY: sys.exit(0)

R = pd.concat([pd.read_csv(f, sep='\t') for f in sorted(glob.glob(f'{OUT}/parts/*.tsv'))])
R.to_csv(f'{OUT}/table_external_state_replication_long.tsv', sep='\t', index=False)
per = R[R.source != 'all external']
W = pd.DataFrame({
    'state_name': pd.Series(NM), 'compartment': pd.Series(SC),
    'pooled_best_AUROC': R[R.source == 'all external'].set_index('state').best_AUROC,
    'pooled_replicated': R[R.source == 'all external'].set_index('state').replicated,
    'sources_tested': per.dropna(subset=['best_AUROC']).groupby('state').size(),
    'sources_replicated': per.groupby('state').replicated.sum(),
    'sources_replicated_names': per[per.replicated == True].groupby('state').source.agg(', '.join)}).loc[list(SS)]
W[['sources_tested', 'sources_replicated']] = W[['sources_tested', 'sources_replicated']].fillna(0).astype(int)
W.index.name = 'state'
W.to_csv(f'{OUT}/table_external_state_replication.tsv', sep='\t')
print(W.groupby('compartment').agg(states=('state_name', 'size'), pooled_replicated=('pooled_replicated', 'sum'),
                                   in_ge1_source=('sources_replicated', lambda x: (x >= 1).sum())).to_string())

