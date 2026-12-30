"""External single-cell cohort, step e: 1,000-set matched null for external recovery.

external_recovery_specificity uses 50 matched random gene sets per state, which gives coarse
empirical P values. Here each state is compared with 1,000 random gene sets matched gene-by-gene on
mean expression and detection rate (20 x 5 bins), on the same pooled external cells, embedding and
clusters as external_state_recovery.

To make 103,000 scorings feasible, scoring is vectorised and applied identically to the observed
signature and to every random set: score = mean expression of the set minus the mean of control
genes from the same 25 expression bins (as in scanpy score_genes, but using each bin's mean over all
its genes instead of a random draw of 50). Best-cluster AUROC (cluster of >= 20 cells against the
rest of the compartment) is computed from ranks.

Output: results/v3_external/specificity/null1000_<comp>.tsv and table_external_null1000.tsv, merged
into the specificity table by the summary step.
"""
import os, sys, json, glob, warnings
import numpy as np, pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.external_cohort import load_external_cells, embed
OUT = f'{os.environ.get("V3_EXT_OUT", ROOT + "/results/v3_external")}/specificity'
INP = f'{ROOT}/results/v3_fna/inputs'
SS = json.load(open(f'{INP}/state_signatures.json')); SC = json.load(open(f'{INP}/state_compartment.json'))
NSET = 1000

if len(sys.argv) > 1 and sys.argv[1] == 'run':
    A = load_external_cells()
    for comp in sorted(set(SC.values())):
        fn = f"{OUT}/null1000_{comp.replace('/', '_')}.tsv"
        if os.path.exists(fn): continue
        states = [s for s in SS if SC[s] == comp]
        b = A[A.obs.compartment == comp]
        if b.n_obs > 30000: b = b[np.random.default_rng(0).choice(b.n_obs, 30000, replace=False)]
        b = b.copy(); embed(b)                                   # same subsample, embedding and clusters as external_recovery_specificity
        cl = b.obs.hc.astype(str).values
        cls = [c for c in pd.unique(cl) if 20 <= (cl == c).sum() < len(cl)]
        masks = np.array([cl == c for c in cls]); n1 = masks.sum(1); n0 = len(cl) - n1
        X = b.X.tocsc().astype(np.float32)
        mean = np.asarray(X.mean(0)).ravel(); det = np.asarray((X > 0).mean(0)).ravel()
        mb = pd.qcut(pd.Series(mean).rank(method='first'), 20, labels=False).values
        db = pd.qcut(pd.Series(det).rank(method='first'), 5, labels=False).values
        key = mb * 5 + db; pools = {k: np.where(key == k)[0] for k in np.unique(key)}
        # control bins (25 bins on mean expression, as scanpy score_genes)
        cbin = pd.qcut(pd.Series(mean).rank(method='first'), 25, labels=False).values
        binmean = np.vstack([np.asarray(X[:, cbin == k].mean(1)).ravel() for k in range(25)])   # 25 x cells

        def best_auc(idx):
            s = np.asarray(X[:, idx].mean(1)).ravel() - binmean[cbin[idx]].mean(0)
            r = rankdata(s)
            auc = ((masks * r).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
            return auc.max()

        vn = pd.Index(b.var_names); rng = np.random.default_rng(0); rows = []
        for s in states:
            idx = vn.get_indexer([x for x in SS[s] if x in vn])
            obs = best_auc(idx)
            nl = np.array([best_auc(np.array([rng.choice(pools[key[i]]) for i in idx])) for _ in range(NSET)])
            rows.append(dict(state=s, compartment=comp, best_AUROC_fast=obs, null1000_median=float(np.median(nl)),
                             null1000_p95=float(np.quantile(nl, 0.95)), null1000_p=(1 + (nl >= obs).sum()) / (1 + NSET)))
        pd.DataFrame(rows).to_csv(fn, sep='\t', index=False)
        print(comp, b.n_obs, 'cells', len(cls), 'clusters', flush=True)
    sys.exit(0)

# ---------------- merge into the specificity table
N = pd.concat([pd.read_csv(f, sep='\t') for f in sorted(glob.glob(f'{OUT}/null1000_*.tsv'))])
N['null1000_FDR'] = multipletests(N.null1000_p, method='fdr_bh')[1]
N.to_csv(f'{OUT}/table_external_null1000.tsv', sep='\t', index=False)
T = pd.read_csv(f'{OUT}/table_external_specificity.tsv', sep='\t')
T = T.drop(columns=[c for c in T.columns if c.startswith('null1000') or c == 'best_AUROC_fast' or c.startswith('recovered_specific')])
T = T.merge(N.drop(columns='compartment'), on='state', how='left')
T['recovered_specific'] = T.recovered & T.recovered_one_to_one & (T.null1000_FDR < 0.05)
T.to_csv(f'{OUT}/table_external_specificity.tsv', sep='\t', index=False)
summ = json.load(open(f'{OUT}/summary.json'))
summ.update(null_sets=NSET, r_fast_vs_scanpy_best_AUROC=float(np.corrcoef(T.best_AUROC, T.best_AUROC_fast)[0, 1]),
            recovered_and_beat_null1000_FDR05=int((T.recovered & (T.null1000_FDR < 0.05)).sum()),
            recovered_specific=int(T.recovered_specific.sum()),
            recovered_specific_by_compartment=T.groupby('compartment').recovered_specific.sum().astype(int).to_dict())
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1, default=str)
print(json.dumps({k: summ[k] for k in ['null_sets', 'r_fast_vs_scanpy_best_AUROC', 'recovered_and_beat_null1000_FDR05', 'recovered_specific', 'recovered_specific_by_compartment']}, indent=1))
