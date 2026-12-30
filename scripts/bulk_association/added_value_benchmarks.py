"""Benchmarks for the information that states add beyond bulk pathways.

Base result (single_cell_added_value, D): likelihood-ratio test of adding a state score to covariates + 10 PCs of the 66 bulk
pathway scores. Benchmarks, all in TCGA, N1 and ETE, BH FDR across the 103 states per model:
  PCs        5, 10 or 20 bulk-pathway PCs
  +TDS       10 PCs + the TCGA thyroid differentiation score
  deconv     conventional deconvolution: non-negative least squares of each TCGA sample on the atlas compartment
             reference profiles (mean expression per compartment, top 50 marker genes per compartment), giving
             compartment fractions; model = covariates + fractions, and covariates + fractions + 10 PCs
  random     the same test for expression-matched random 25-gene sets (genes drawn from the same TCGA
             mean-expression bin as each state gene), 5 replicates of 103 sets; FDR within each replicate
Output: results/v3_invasion/added_value/benchmarks/
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import nnls
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.discovery_inputs import load_discovery_inputs, score, zscore
D = load_discovery_inputs()
Et, COV, ENDP_T, S_t, SIG, KIND = D.Et, D.COV, D.ENDP_T, D.S_t, D.SIG, D.KIND
z = zscore
OUT = f'{ROOT}/results/v3_invasion/added_value/benchmarks'; os.makedirs(OUT, exist_ok=True)
GS = json.load(open(f'{ROOT}/data/processed/gene_sets_used.json'))
CM = pd.read_csv(f'{ROOT}/results/v3_fna/inputs/sc_compartment_means.tsv.gz', sep='\t', index_col=0)
EPS = ['N1', 'ETE']
states = [k for k in SIG if KIND[k] == 'state']

B_t = pd.DataFrame({k: score(Et, v)[0] for k, v in GS.items()})
Zb = (B_t - B_t.mean()) / B_t.std(); ok = Zb.dropna().index
U = np.linalg.svd(Zb.loc[ok].values, full_matrices=False)[0]
PCS = {k: pd.DataFrame(U[:, :k], index=ok, columns=[f'bPC{i}' for i in range(k)]) for k in (5, 10, 20)}
TDS_G = ['DIO1', 'DIO2', 'DUOX1', 'DUOX2', 'FOXE1', 'GLIS3', 'NKX2-1', 'PAX8', 'SLC26A4', 'SLC5A5', 'SLC5A8', 'TG', 'TPO', 'TSHR', 'THRA', 'THRB']
TDS = score(Et, TDS_G)[0].rename('TDS')

# ---- conventional deconvolution (NNLS on atlas compartment means)
CMg = CM.loc[CM.index.intersection(Et.columns)] if CM.index.dtype == object and CM.shape[0] > CM.shape[1] else CM.T.loc[CM.columns.intersection(Et.columns)]
CMg = CMg.astype(float)
mk = set()
for c in CMg.columns:
    other = CMg.drop(columns=c).max(1)
    mk |= set((np.log2(CMg[c] + 0.1) - np.log2(other + 0.1)).nlargest(50).index)
mk = sorted(mk)
ref = np.expm1(CMg.loc[mk].values)                  # atlas means are log1p-scale
lin = 2 ** Et[mk] - 1                                   # back to linear TPM scale
FR = pd.DataFrame([nnls(ref, lin.loc[i].values)[0] for i in lin.index], index=lin.index, columns=[f'frac_{c}' for c in CMg.columns])
FR = FR.div(FR.sum(1), axis=0).fillna(0)
FR = FR.loc[:, FR.std() > 0]
FR.iloc[:, :-1].to_csv(f'{OUT}/tcga_deconvolution_fractions.tsv', sep='\t')
FRm = FR.iloc[:, :-1]                                   # drop one column (fractions sum to 1)
print('deconvolution: compartments', list(CMg.columns), 'marker genes', len(mk))


def fit(y, X):
    d = pd.concat([y.rename('y'), X], axis=1).dropna()
    return sm.Logit(d.y, sm.add_constant(d.drop(columns='y'))).fit(disp=0, maxiter=300), d


def lrt(y, base, add):
    f0, d0 = fit(y, base)
    f1, _ = fit(y, pd.concat([base, add], axis=1).loc[d0.index])
    return stats.chi2.sf(2 * (f1.llf - f0.llf), 1)


MODELS = {'5 PCs': lambda: pd.concat([COV, PCS[5]], axis=1), '10 PCs': lambda: pd.concat([COV, PCS[10]], axis=1),
          '20 PCs': lambda: pd.concat([COV, PCS[20]], axis=1), '10 PCs + TDS': lambda: pd.concat([COV, PCS[10], TDS], axis=1),
          'deconvolution': lambda: pd.concat([COV, FRm], axis=1), 'deconvolution + 10 PCs': lambda: pd.concat([COV, FRm, PCS[10]], axis=1)}
rows = []
for m, base in MODELS.items():
    b = base()
    for ep in EPS:
        for k in states:
            rows.append(dict(model=m, endpoint=ep, signature=k, p=lrt(ENDP_T[ep], b, (S_t[k] / S_t[k].std()).rename('x'))))
R = pd.DataFrame(rows)
for (m, ep), d in R.groupby(['model', 'endpoint']): R.loc[d.index, 'FDR'] = multipletests(d.p, method='fdr_bh')[1]
R.to_csv(f'{OUT}/table_states_beyond_models.tsv', sep='\t', index=False)

# ---- expression-matched random gene sets
rng = np.random.default_rng(0)
gm = Et.mean(); bins = pd.qcut(gm.rank(method='first'), 20, labels=False)
members = {b_: np.array(bins.index[bins == b_]) for b_ in range(20)}
rnd = []
base10 = MODELS['10 PCs']()
for rep in range(5):
    for ep in EPS:
        ps = []
        for k in states:
            gg = [x for x in SIG[k] if x in Et.columns]
            rs = [rng.choice(members[bins[x]]) for x in gg]
            s = z(Et[rs]).mean(1)
            ps.append(lrt(ENDP_T[ep], base10, (s / s.std()).rename('x')))
        rnd.append(dict(replicate=rep, endpoint=ep, n_sets=len(ps), FDR05=int((multipletests(ps, method='fdr_bh')[1] < 0.05).sum()),
                        p05=int((np.array(ps) < 0.05).sum())))
RN = pd.DataFrame(rnd); RN.to_csv(f'{OUT}/table_random_sets.tsv', sep='\t', index=False)

S = R.groupby(['model', 'endpoint']).apply(lambda d: pd.Series({'states_FDR05': int((d.FDR < 0.05).sum()), 'states_p05': int((d.p < 0.05).sum())})).reset_index()
for ep in EPS:
    rr = RN[RN.endpoint == ep]
    S = pd.concat([S, pd.DataFrame([dict(model='random matched 25-gene sets vs 10 PCs (median of 5 x 103)', endpoint=ep,
                                         states_FDR05=float(rr.FDR05.median()), states_p05=float(rr.p05.median()))])], ignore_index=True)
S.to_csv(f'{OUT}/table_benchmark_summary.tsv', sep='\t', index=False)
print(S.to_string())
