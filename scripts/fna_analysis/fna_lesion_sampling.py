"""Bulk FNA: lesion sampling and the fidelity of the readout.

E-MTAB-16876: 8 cancers where the needle sampled the nodule, 6 cancers where it missed, 6 benign nodules.
 (1) Group contrasts for composites (mean of z-scored signature scores): malignant states, invasion-linked
     shortlist states (Table S14), and each TME compartment. AUROC sampled vs missed and sampled vs benign;
     exact permutation P (all relabellings of the two groups), bootstrap 95% CI (2,000 resamples within group).
     Per-signature AUROCs with exact P and BH FDR are also written.
 (2) Is co-expression just a difference between the three groups? For every state, gene-gene coherence in FNA
     (mean pairwise Spearman, as in fna_retention.py) before and after centring each gene within group,
     each against 200 expression-matched random gene sets.
Output: results/v3_fna/groups/
"""
import os, json, itertools, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v3_fna/groups'; os.makedirs(OUT, exist_ok=True)
INP = f'{ROOT}/results/v3_fna/inputs'
SS = json.load(open(f'{INP}/state_signatures.json')); SC = json.load(open(f'{INP}/state_compartment.json'))
NM = json.load(open(f'{INP}/state_names.json'))
fna = pd.read_csv(f'{ROOT}/data/processed/emtab16876_fna_gene_rma.tsv.gz', sep='\t', index_col=0).T.astype(float)
sd = pd.read_csv(f'{ROOT}/data/raw/E-MTAB-16876/E-MTAB-16876.sdrf.txt', sep='\t').set_index('Assay Name').loc[fna.index]
grp = pd.Series(np.where(sd['Characteristics[disease]'] == 'thyroid cancer',
                         np.where(sd['Characteristics[nodule_punctured]'] == 'yes', 'sampled', 'missed'), 'benign'), index=fna.index)
print(grp.value_counts().to_dict())
ret = pd.read_csv(f'{ROOT}/results/v3_fna/retention/table_signature_retention.tsv', sep='\t')
ID = {v: k for k, v in NM.items()}
ret = ret[ret.tier == 'state'].assign(state_id=lambda d: d.signature.map(lambda x: ID.get(x, x))).set_index('state_id')
short = pd.read_csv(f'{ROOT}/results/v3_figures/supp_tables/tsv/Table_S14.tsv', sep='\t')
z = lambda d: (d - d.mean()) / d.std(ddof=0).replace(0, 1)
S = pd.DataFrame({s: z(fna[[x for x in g if x in fna.columns]]).mean(1) for s, g in SS.items()})
rng = np.random.default_rng(0)


def exact_auc(sc_, a, b):
    ia, ib = list(grp.index[grp == a]), list(grp.index[grp == b]); pool = ia + ib
    obs = roc_auc_score(np.r_[np.ones(len(ia)), np.zeros(len(ib))], sc_[pool])
    null = []
    for comb in itertools.combinations(range(len(pool)), len(ia)):
        y = np.zeros(len(pool)); y[list(comb)] = 1; null.append(roc_auc_score(y, sc_[pool]))
    null = np.array(null)
    p = float((np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-12).mean())
    bs = []
    for _ in range(2000):
        xa = rng.choice(sc_[ia].values, len(ia)); xb = rng.choice(sc_[ib].values, len(ib))
        bs.append(roc_auc_score(np.r_[np.ones(len(ia)), np.zeros(len(ib))], np.r_[xa, xb]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return obs, p, lo, hi


NM_ = json.load(open(f'{ROOT}/results/v3_fna/inputs/state_names.json'))
RET_READ = pd.read_csv(f'{ROOT}/results/v3_fna/retention/table_signature_retention.tsv', sep='\t').set_index('signature').FNA_readout.to_dict()
COMPS = {'Malignant states (16)': [s for s in SS if SC[s] == 'Malignant thyrocyte'],
         'Malignant states retained in FNA (12)': [s for s in SS if SC[s] == 'Malignant thyrocyte' and RET_READ.get(NM_[s]) == 'retained, lesion/tissue-derived'],
         'Shortlist: higher in N1': short[short.direction_N1 == 'higher in N1'].state_id.tolist(),
         'Shortlist: lower in N1': short[short.direction_N1 == 'lower in N1'].state_id.tolist()}
for c in sorted(set(SC.values()) - {'Malignant thyrocyte'}):
    COMPS[f'{c} states'] = [s for s in SS if SC[s] == c]
rows = []
for name, ss in COMPS.items():
    ss = [s for s in ss if s in S.columns]
    sc_ = z(S[ss]).mean(1)
    for a, b in (('sampled', 'missed'), ('sampled', 'benign')):
        obs, p, lo, hi = exact_auc(sc_, a, b)
        rows.append(dict(composite=name, n_states=len(ss), comparison=f'{a} vs {b}', AUROC=obs, CI95_low=lo, CI95_high=hi, exact_p=p))
G = pd.DataFrame(rows)
for cmp_ in G.comparison.unique():
    m = G.comparison == cmp_; G.loc[m, 'FDR'] = multipletests(G.loc[m, 'exact_p'], method='fdr_bh')[1]
G.to_csv(f'{OUT}/table_group_composites.tsv', sep='\t', index=False)
print(G.round(3).to_string())

# per state
prow = []
for s in S.columns:
    r = dict(state=s, state_name=NM.get(s, s), compartment=SC[s], FNA_readout=ret.FNA_readout.get(s, np.nan))
    for a, b in (('sampled', 'missed'), ('sampled', 'benign')):
        obs, p, lo, hi = exact_auc(S[s], a, b)
        r[f'AUROC_{a}_vs_{b}'] = obs; r[f'exact_p_{a}_vs_{b}'] = p
    prow.append(r)
P = pd.DataFrame(prow)
for c in ('sampled_vs_missed', 'sampled_vs_benign'):
    P[f'FDR_{c}'] = multipletests(P[f'exact_p_{c}'], method='fdr_bh')[1]
P.to_csv(f'{OUT}/table_state_group_auroc.tsv', sep='\t', index=False)

# ---------------------------------------------------------------- (2) within-group coherence
RK = fna.rank()
RK = (RK - RK.mean()) / RK.std(ddof=0).replace(0, 1)
RKw = RK - RK.groupby(grp).transform('mean')
RKw = RKw / RKw.std(ddof=0).replace(0, 1)
gm = fna.mean()
bins = pd.qcut(gm.rank(method='first'), 25, labels=False)
members = {b: np.array(bins.index[bins == b]) for b in range(25)}


def coh(R, genes):
    X = R[genes].values; C = (X.T @ X) / X.shape[0]
    return C[np.triu_indices_from(C, 1)].mean()


crow = []
for s, g in SS.items():
    gg = [x for x in g if x in fna.columns]
    nulls = {k: [] for k in ('raw', 'within')}
    for _ in range(200):
        rs = list({rng.choice(members[b]) for b in bins[gg].values})
        nulls['raw'].append(coh(RK, rs)); nulls['within'].append(coh(RKw, rs))
    r = dict(state=s, state_name=NM.get(s, s), compartment=SC[s], FNA_readout=ret.FNA_readout.get(s, np.nan))
    for k, R in (('raw', RK), ('within', RKw)):
        c = coh(R, gg); nl = np.array(nulls[k])
        r[f'coherence_{k}'] = c; r[f'excess_{k}'] = c - np.median(nl); r[f'p_{k}'] = (1 + (nl >= c).sum()) / 201
    crow.append(r)
W = pd.DataFrame(crow)
for k in ('raw', 'within'): W[f'FDR_{k}'] = multipletests(W[f'p_{k}'], method='fdr_bh')[1]
W.to_csv(f'{OUT}/table_within_group_coherence.tsv', sep='\t', index=False)
rt = W[W.FNA_readout == 'retained, lesion/tissue-derived']
summ = {'groups': grp.value_counts().to_dict(), 'retained_states': len(rt),
        'retained_still_coherent_within_group_FDR05': int((rt.FDR_within < 0.05).sum()),
        'median_excess_raw_retained': float(rt.excess_raw.median()), 'median_excess_within_retained': float(rt.excess_within.median()),
        'states_sampled_vs_missed_FDR05': int((P.FDR_sampled_vs_missed < 0.05).sum()),
        'states_sampled_vs_benign_FDR05': int((P.FDR_sampled_vs_benign < 0.05).sum())}
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1); print(json.dumps(summ, indent=1))
