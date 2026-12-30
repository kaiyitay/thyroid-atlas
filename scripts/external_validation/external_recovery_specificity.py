"""External single-cell cohort, step d: distinctness of the recovered states.

Recovery in external_state_recovery asked only whether SOME external cluster matched each state, so several atlas states could
be "recovered" by the same cluster. Here, on the pooled external cells of each compartment (same cells, embedding
and clustering as external_state_recovery's 'all external' run):
  matrix      AUROC of every state signature for every cluster (>= 20 cells) vs the rest of the compartment
  margin      best minus second-best cluster AUROC for each state, and the number of states whose best cluster
              is shared with another recovered state
  one-to-one  Hungarian assignment of states to clusters (each cluster used once) maximising total AUROC;
              states still >= 0.8 under one-to-one matching
  matched null per state, 50 random gene sets matched gene-by-gene on mean expression and detection rate
              (20 x 5 bins); empirical P of the observed best-cluster AUROC
Run one compartment per process (argv), then without arguments to summarise.
Output: results/v3_external/specificity/
"""
import os, sys, json, glob, warnings
import numpy as np, pandas as pd, scanpy as sc
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.external_cohort import load_external_cells, embed
OUT = f'{os.environ.get("V3_EXT_OUT", ROOT + "/results/v3_external")}/specificity'; os.makedirs(OUT, exist_ok=True)
INP = f'{ROOT}/results/v3_fna/inputs'
SS = json.load(open(f'{INP}/state_signatures.json')); SC = json.load(open(f'{INP}/state_compartment.json'))
NM = json.load(open(f'{INP}/state_names.json'))
ONLY = sys.argv[1:]

if ONLY:
    A = load_external_cells()
    rng = np.random.default_rng(0)
    for comp in ONLY:
        states = [s for s in SS if SC[s] == comp]
        b = A[A.obs.compartment == comp]
        if b.n_obs > 30000: b = b[np.random.default_rng(0).choice(b.n_obs, 30000, replace=False)]
        b = b.copy(); embed(b)
        cl = b.obs.hc.astype(str); cls = [c for c in cl.unique() if 20 <= (cl == c).sum() < len(cl)]
        Y = {c: (cl == c).values for c in cls}
        X = b.X.tocsc() if hasattr(b.X, 'tocsc') else b.X
        mean = np.asarray(b.X.mean(0)).ravel(); det = np.asarray((b.X > 0).mean(0)).ravel()
        mb = pd.qcut(pd.Series(mean).rank(method='first'), 20, labels=False).values
        db = pd.qcut(pd.Series(det).rank(method='first'), 5, labels=False).values
        key = mb * 5 + db; pools = {k: np.where(key == k)[0] for k in np.unique(key)}
        vn = pd.Index(b.var_names)

        def best_auc(genes):
            sc.tl.score_genes(b, genes, score_name='sig', random_state=0)
            return {c: roc_auc_score(Y[c], b.obs.sig) for c in cls}

        M, NUL = {}, {}
        for s in states:
            gg = [x for x in SS[s] if x in vn]
            M[s] = best_auc(gg)
            idx = vn.get_indexer(gg); nl = []
            for _ in range(50):
                rs = [vn[rng.choice(pools[key[i]])] for i in idx]
                nl.append(max(best_auc(rs).values()))
            NUL[s] = nl
        Mx = pd.DataFrame(M).T                    # states x clusters
        Mx.to_csv(f"{OUT}/matrix_{comp.replace('/', '_')}.tsv", sep='\t')
        pd.DataFrame(NUL).T.to_csv(f"{OUT}/null_{comp.replace('/', '_')}.tsv", sep='\t')
        print(comp, b.n_obs, 'cells', len(cls), 'clusters', flush=True)
    sys.exit(0)

# ---------------------------------------------------------------- summary
rows = []
for f in sorted(glob.glob(f'{OUT}/matrix_*.tsv')):
    comp = os.path.basename(f)[7:-4]
    Mx = pd.read_csv(f, sep='\t', index_col=0); NL = pd.read_csv(f.replace('matrix_', 'null_'), sep='\t', index_col=0)
    best = Mx.max(1); bc = Mx.idxmax(1); second = Mx.apply(lambda r: r.nlargest(2).iloc[-1] if len(r) > 1 else np.nan, axis=1)
    rec = best >= 0.8
    shared = bc[rec].map(bc[rec].value_counts()) > 1
    ri, ci = linear_sum_assignment(-Mx.values)
    o2o = pd.Series(np.nan, index=Mx.index); o2o.iloc[ri] = Mx.values[ri, ci]
    p = pd.Series({s: (1 + (NL.loc[s] >= best[s]).sum()) / (1 + NL.shape[1]) for s in Mx.index})
    for s in Mx.index:
        rows.append(dict(state=s, state_name=NM.get(s, s), compartment=comp, n_clusters=Mx.shape[1], best_AUROC=best[s],
                         best_cluster=bc[s], second_best_AUROC=second[s], margin=best[s] - second[s], recovered=bool(rec[s]),
                         best_cluster_shared_with_other_recovered_state=bool(shared.get(s, False)),
                         one_to_one_AUROC=o2o[s], recovered_one_to_one=bool(o2o[s] >= 0.8) if pd.notna(o2o[s]) else False,
                         matched_null_median=float(NL.loc[s].median()), matched_null_p=float(p[s])))
R = pd.DataFrame(rows)
from statsmodels.stats.multitest import multipletests
R['matched_null_FDR'] = multipletests(R.matched_null_p, method='fdr_bh')[1]
R.to_csv(f'{OUT}/table_external_specificity.tsv', sep='\t', index=False)
summ = {'states': len(R), 'recovered_pooled': int(R.recovered.sum()),
        'recovered_sharing_best_cluster': int((R.recovered & R.best_cluster_shared_with_other_recovered_state).sum()),
        'distinct_clusters_used_by_recovered': int(R[R.recovered].groupby('compartment').best_cluster.nunique().sum()),
        'recovered_one_to_one': int(R.recovered_one_to_one.sum()),
        'recovered_and_beat_matched_null_FDR05': int((R.recovered & (R.matched_null_FDR < 0.05)).sum()),
        'median_margin_recovered': float(R[R.recovered].margin.median()),
        'by_compartment': R.groupby('compartment').agg(n=('state', 'size'), recovered=('recovered', 'sum'),
                                                       one_to_one=('recovered_one_to_one', 'sum')).to_dict('index')}
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1, default=str); print(json.dumps(summ, indent=1, default=str))
