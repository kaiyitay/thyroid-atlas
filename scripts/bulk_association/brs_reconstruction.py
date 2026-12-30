"""BRAF-like vs RAS-like transcriptional subtype (BRS) and the TCGA invasion associations.

The published 71-gene BRAFV600E-RAS score (TCGA 2014) was not available offline, so it is
reconstructed in TCGA-THCA by the published approach:
  genes   the 71 genes most different between BRAF V600E and RAS-hotspot tumours (Welch t on
          log2 TPM+1, genes with mean log2 TPM+1 >= 1), as in the original 71-gene set
  score   each tumour's z-scored expression of the 71 genes correlated (Pearson) with the BRAF and
          the RAS centroid; rBRS = (r_RAS - r_BRAF) / 2, from -1 (BRAF-like) to +1 (RAS-like)
Leave-one-out check: for each mutant tumour the genes and centroids are re-derived without it.

Analyses (N1, base covariates as state_invasion_association):
  A  Spearman r of each state score with rBRS (all tumours)
  B  state N1 association after adding rBRS to the base model (BH FDR across 103 states)
  C  rBRS N1 association (base model with and without BRAF V600E), and its attenuation when each
     state, or each compartment composite, is added (percent change in log OR)
  D  within BRAF wild-type tumours: rBRS and N1; state N1 associations with and without rBRS
Output: results/v3_invasion/brs/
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
cl, COV, ENDP_T, S_t, Et = D.cl, D.COV, D.ENDP_T, D.S_t, D.Et
SIG, KIND, CMP, braf, ras = D.SIG, D.KIND, D.CMP, D.braf, D.ras
OUT = f'{ROOT}/results/v3_invasion/brs'; os.makedirs(OUT, exist_ok=True)
states = [k for k in SIG if KIND[k] == 'state']
N1 = ENDP_T['N1']
idx = Et.index
isB = pd.Series([p in braf for p in idx], index=idx); isR = pd.Series([p in ras for p in idx], index=idx) & ~isB
expr = Et.loc[:, Et.mean() >= 1]
print('BRAF V600E', int(isB.sum()), 'RAS', int(isR.sum()), 'genes considered', expr.shape[1])


def brs_genes(mB, mR):
    t = stats.ttest_ind(expr[mB], expr[mR], equal_var=False).statistic
    return pd.Series(t, index=expr.columns).abs().nlargest(71).index


def brs_score(genes, mB, mR, rows):
    Z = (expr[genes] - expr[genes].mean()) / expr[genes].std()
    cB, cR = Z[mB].mean(), Z[mR].mean()
    zr = Z.loc[rows]
    rB = zr.apply(lambda r: np.corrcoef(r, cB)[0, 1], axis=1); rR = zr.apply(lambda r: np.corrcoef(r, cR)[0, 1], axis=1)
    return (rR - rB) / 2


G71 = brs_genes(isB, isR)
BRS = brs_score(G71, isB, isR, idx).rename('rBRS')
# leave-one-out for the mutant tumours used to define the score
loo = {}
for p in idx[isB | isR]:
    mB, mR = isB.copy(), isR.copy(); mB[p] = False; mR[p] = False
    loo[p] = brs_score(brs_genes(mB, mR), mB, mR, [p]).iloc[0]
loo = pd.Series(loo)
auc = lambda s: stats.mannwhitneyu(s[isR.reindex(s.index)], s[isB.reindex(s.index)]).statistic / (isR.reindex(s.index).sum() * isB.reindex(s.index).sum())
qc = dict(n_genes=len(G71), AUROC_RAS_vs_BRAF_insample=float(auc(BRS[isB | isR])), AUROC_RAS_vs_BRAF_leave_one_out=float(auc(loo)),
          r_insample_vs_loo=float(np.corrcoef(BRS[loo.index], loo)[0, 1]),
          median_rBRS_BRAF=float(BRS[isB].median()), median_rBRS_RAS=float(BRS[isR].median()),
          median_rBRS_wildtype_nonRAS=float(BRS[~isB & ~isR].median()),
          frac_BRAF_wildtype_BRAF_like=float((BRS[~isB] < 0).mean()))
pd.Series(list(G71), name='gene').to_csv(f'{OUT}/rbrs_genes.tsv', sep='\t', index=False)
BRS.to_frame().assign(BRAF_V600E=isB, RAS=isR).to_csv(f'{OUT}/rbrs_per_patient.tsv', sep='\t')

TDS = score(Et, ['DIO1', 'DIO2', 'DUOX1', 'DUOX2', 'FOXE1', 'GLIS3', 'NKX2-1', 'PAX8', 'SLC26A4', 'SLC5A5', 'SLC5A8', 'TG', 'TPO', 'TSHR', 'THRA', 'THRB'])[0]
qc['r_rBRS_TDS'] = float(stats.spearmanr(BRS, TDS.reindex(idx), nan_policy='omit')[0])
zs = lambda s: (s / s.std()).rename('x')


def fit(X):
    d = pd.concat([N1.rename('y'), X], axis=1).dropna()
    return sm.Logit(d.y, sm.add_constant(d.drop(columns='y'))).fit(disp=0, maxiter=300), d


BASE = list(COV.columns)
# ---- A, B
rows = []
for k in states:
    f0, _ = fit(pd.concat([COV, zs(S_t[k])], axis=1))
    f1, _ = fit(pd.concat([COV, zs(BRS).rename('rBRS'), zs(S_t[k])], axis=1))
    rows.append(dict(state=k, compartment=CMP[k], r_with_rBRS=stats.spearmanr(S_t[k].reindex(idx), BRS, nan_policy='omit')[0],
                     OR_base=np.exp(f0.params['x']), p_base=f0.pvalues['x'], OR_plus_rBRS=np.exp(f1.params['x']), p_plus_rBRS=f1.pvalues['x']))
A = pd.DataFrame(rows)
# base FDR taken from the main association table (BH across all 123 atlas signatures, as in the paper)
MAIN = pd.read_csv(f'{ROOT}/results/v3_invasion/table_invasion_association.tsv', sep='\t', index_col=0)
A['FDR_base'] = A.state.map(MAIN['FDR_adj|N1'])
A['FDR_plus_rBRS'] = multipletests(A.p_plus_rBRS, method='fdr_bh')[1]

# ---- C: rBRS association and attenuation
fb, db = fit(pd.concat([COV, zs(BRS).rename('rBRS')], axis=1))
fnb, _ = fit(pd.concat([COV.drop(columns='BRAF'), zs(BRS).rename('rBRS')], axis=1))
b0 = fb.params['rBRS']
att = []
for k in states:
    f, _ = fit(pd.concat([COV, zs(BRS).rename('rBRS'), zs(S_t[k])], axis=1).loc[db.index])
    att.append(100 * (1 - f.params['rBRS'] / b0))
A['rBRS_logOR_attenuation_pct'] = att
comp_rows = []
for c in sorted(set(CMP[k] for k in states)):
    ks = [k for k in states if CMP[k] == c]
    comp = ((S_t[ks] - S_t[ks].mean()) / S_t[ks].std()).mean(1)
    f, _ = fit(pd.concat([COV, zs(BRS).rename('rBRS'), zs(comp)], axis=1).loc[db.index])
    comp_rows.append(dict(compartment=c, n_states=len(ks), rBRS_logOR_attenuation_pct=100 * (1 - f.params['rBRS'] / b0),
                          OR_rBRS_adjusted=np.exp(f.params['rBRS']), p_rBRS_adjusted=f.pvalues['rBRS'],
                          OR_composite=np.exp(f.params['x']), p_composite=f.pvalues['x']))
up = A[(A.FDR_base < 0.05) & (A.OR_base > 1)].state.tolist()
comp_up = ((S_t[up] - S_t[up].mean()) / S_t[up].std()).mean(1)
f, _ = fit(pd.concat([COV, zs(BRS).rename('rBRS'), zs(comp_up)], axis=1).loc[db.index])
comp_rows.append(dict(compartment=f'composite of {len(up)} states higher in N1', n_states=len(up),
                      rBRS_logOR_attenuation_pct=100 * (1 - f.params['rBRS'] / b0), OR_rBRS_adjusted=np.exp(f.params['rBRS']),
                      p_rBRS_adjusted=f.pvalues['rBRS'], OR_composite=np.exp(f.params['x']), p_composite=f.pvalues['x']))
f, _ = fit(pd.concat([COV, zs(BRS).rename('rBRS'), zs(TDS).rename('x')], axis=1).loc[db.index])
comp_rows.append(dict(compartment='thyroid differentiation score (TDS)', n_states=0, rBRS_logOR_attenuation_pct=100 * (1 - f.params['rBRS'] / b0),
                      OR_rBRS_adjusted=np.exp(f.params['rBRS']), p_rBRS_adjusted=f.pvalues['rBRS'], OR_composite=np.exp(f.params['x']), p_composite=f.pvalues['x']))
C = pd.DataFrame(comp_rows)

# ---- D: within BRAF wild-type
wt = ~isB
def fitw(X):
    d = pd.concat([N1.rename('y'), X], axis=1).loc[wt[wt].index].dropna()
    return sm.Logit(d.y, sm.add_constant(d.drop(columns='y'))).fit(disp=0, maxiter=300), d
bw = [c for c in BASE if c != 'BRAF']
fw, _ = fitw(pd.concat([COV[bw], zs(BRS).rename('rBRS')], axis=1))
pw0, pw1 = [], []
for k in states:
    f0, _ = fitw(pd.concat([COV[bw], zs(S_t[k])], axis=1)); f1, _ = fitw(pd.concat([COV[bw], zs(BRS).rename('rBRS'), zs(S_t[k])], axis=1))
    pw0.append(f0.pvalues['x']); pw1.append(f1.pvalues['x'])
A['FDR_wildtype'] = multipletests(pw0, method='fdr_bh')[1]; A['FDR_wildtype_plus_rBRS'] = multipletests(pw1, method='fdr_bh')[1]
A['OR_wildtype_plus_rBRS'] = np.nan
A.to_csv(f'{OUT}/table_states_rbrs.tsv', sep='\t', index=False)
C.to_csv(f'{OUT}/table_rbrs_attribution.tsv', sep='\t', index=False)

n1 = A.FDR_base < 0.05
summ = dict(qc, OR_rBRS_N1_base=float(np.exp(b0)), p_rBRS_N1_base=float(fb.pvalues['rBRS']),
            OR_rBRS_N1_without_BRAF=float(np.exp(fnb.params['rBRS'])), p_rBRS_N1_without_BRAF=float(fnb.pvalues['rBRS']),
            OR_rBRS_N1_BRAF_wildtype=float(np.exp(fw.params['rBRS'])), p_rBRS_N1_BRAF_wildtype=float(fw.pvalues['rBRS']),
            states_N1_base=int(n1.sum()), states_N1_after_rBRS=int((A.FDR_plus_rBRS < 0.05).sum()),
            of_base_states_still_sig=int((n1 & (A.FDR_plus_rBRS < 0.05)).sum()),
            states_N1_wildtype=int((A.FDR_wildtype < 0.05).sum()), states_N1_wildtype_after_rBRS=int((A.FDR_wildtype_plus_rBRS < 0.05).sum()),
            median_abs_r_states_rBRS=float(A.r_with_rBRS.abs().median()),
            median_r_N1up_states_rBRS=float(A[n1 & (A.OR_base > 1)].r_with_rBRS.median()),
            n_states_abs_r_ge_0_5=int((A.r_with_rBRS.abs() >= 0.5).sum()))
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))
print(C.round(3).to_string())
print(A.sort_values('rBRS_logOR_attenuation_pct', ascending=False).head(12)[['state', 'compartment', 'r_with_rBRS', 'OR_base', 'FDR_base', 'OR_plus_rBRS', 'FDR_plus_rBRS', 'rBRS_logOR_attenuation_pct']].round(3).to_string())
