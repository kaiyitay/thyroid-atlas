"""Independent replication of the TCGA invasion associations in GSE153659 (and, for comparison, GSE60542).

GSE153659  bulk RNA-seq (FPKM) of 24 papillary thyroid microcarcinomas (all <= 1 cm) + 7 paratumour samples.
           Endpoints: regional LN metastasis (7 N1 vs 17 N0); gross ETE (3 vs 21, descriptive only).
           Patients are identified by the initials suffix of the sample title; only tumours are scored.
Scores     As state_invasion_association: mean of within-cohort z-scored log2(FPKM + 1) genes, same 189 signature sets (103 states, 20 cell-restricted pathways, 66 bulk gene sets) plus the
           TCGA thyroid differentiation score (16 genes) as a reference.
Tests      Per signature: Mann-Whitney AUROC for N1.
           Pre-specified cohort-level test: for the signatures significant for N1 in TCGA (adjusted FDR < 0.05),
           do GSE153659 AUROCs point the same way as the TCGA ORs? Statistic = mean signed effect
           (AUROC - 0.5, sign-flipped for TCGA-negative signatures). P from 10,000 permutations of the N1
           labels, which keeps the correlation between signatures: one-sided (same direction) and two-sided
           (any consistent shift, including reversal). Same test run in GSE60542 primaries.
Output     results/v3_invasion/replication/
"""
import os, sys, gzip, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.bulk_cohorts import load_bulk_cohorts
RAW, INP, INV = f'{ROOT}/data/raw', f'{ROOT}/results/v3_fna/inputs', f'{ROOT}/results/v3_invasion'
OUT = f'{INV}/replication'; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
NPERM = 10000

SS = json.load(open(f'{INP}/state_signatures.json')); NM = json.load(open(f'{INP}/state_names.json'))
SIG = {NM.get(k, k): v for k, v in SS.items()}; SIG.update(json.load(open(f'{INP}/tracked_signatures.json')))
SIG.update(json.load(open(f'{ROOT}/data/processed/gene_sets_used.json')))           # 66 bulk gene sets
TDS = ['DIO1', 'DIO2', 'DUOX1', 'DUOX2', 'FOXE1', 'GLIS3', 'NKX2-1', 'PAX8', 'SLC26A4', 'SLC5A5', 'SLC5A8', 'TG', 'TPO', 'TSHR', 'THRA', 'THRB']
SIG['Thyroid differentiation score (TCGA 2014)'] = TDS                                # reference: lower in N1 in TCGA
TA = pd.read_csv(f'{INV}/added_value/A_strength_states_vs_bulk.tsv', sep='\t')     # TCGA adjusted model, all 189 sets
TA = TA[TA.endpoint == 'N1'].set_index('signature')
A = pd.DataFrame({'kind': TA.kind, 'OR_adj|N1': TA.OR, 'FDR_adj|N1': TA.FDR})
CMPA = pd.read_csv(f'{INV}/table_invasion_association.tsv', sep='\t', index_col=0).compartment
A['compartment'] = CMPA.reindex(A.index).fillna('')
STG = pd.read_csv(f'{INV}/table_invasion_association.tsv', sep='\t', index_col=0)['FDR_N1_stage_site']
# TDS in TCGA, same adjusted model as state_invasion_association (fitted below)
assert set(A.index) == set(SIG) - {'Thyroid differentiation score (TCGA 2014)'}, 'signature sets differ'
z = lambda d: (d - d.mean()) / d.std(ddof=0).replace(0, 1)

# ---------------------------------------------------------------- GSE153659
L = [l.rstrip('\n').split('\t') for l in gzip.open(f'{RAW}/GSE153659/GSE153659_series_matrix.txt.gz', 'rt')
     if l.startswith('!Sample_title') or l.startswith('!Sample_characteristics')]
meta = {'title': [x.strip('"') for x in L[0][1:]]}
for l in L[1:]:
    v = [x.strip('"') for x in l[1:]]; meta[v[0].split(':')[0]] = [x.split(': ', 1)[-1] for x in v]
meta = pd.DataFrame(meta).set_index('title')
meta['patient'] = meta.index.str.split('_').str[-1]
fp = pd.read_excel(f'{RAW}/GSE153659/GSE153659_FPKM_Matrix.xlsx').set_index('gene_id')
fp.columns = fp.columns.str.replace('FPKM.S_', '', regex=False)
assert set(fp.columns) == set(meta.index)
gmap = pd.read_csv(f'{RAW}/TCGA_THCA/tcga_genes.tsv', sep='\t')
gmap = gmap.assign(e=gmap.gene_id.str.split('.').str[0]).drop_duplicates('e').set_index('e').gene_name
fp = fp[fp.index.isin(gmap.index)]; fp.index = gmap.loc[fp.index].values
fp = fp.groupby(level=0).mean()
tum = meta[meta['sample type'] == 'papillary thyroid carcinoma']
assert tum.patient.is_unique and len(tum) == 24
E = np.log2(fp[tum.index] + 1).T
E = E.loc[:, (fp[tum.index] > 1).mean(1) >= 0.2]          # expressed in >= 20% of tumours
y153 = {'N1': (tum['lymph node metastasis'] == 'regional lymph node metastasis').astype(int),
        'Gross ETE': (tum['tumor extension (ajcc8th standard)'] == 'gross extrathyroidal extension').astype(int)}
print('GSE153659 tumours:', len(tum), {k: int(v.sum()) for k, v in y153.items()}, 'genes', E.shape[1])


def scores(E):
    S, n = {}, {}
    for k, g in SIG.items():
        gg = [x for x in g if x in E.columns]; n[k] = len(gg)
        S[k] = z(E[gg]).mean(1) if gg else pd.Series(np.nan, E.index)
    return pd.DataFrame(S), pd.Series(n)


S153, N153 = scores(E)

# ---------------------------------------------------------------- GSE60542 primaries
_C = load_bulk_cohorts()
prim60, arr60 = _C.prim, _C.arr
S60, _ = scores(arr60[prim60.index].T)
y60 = (prim60['n0'] == 'N1').astype(int)

# ---------------------------------------------------------------- per-signature AUROC
rows = []
for k in SIG:
    a_ = A.loc[k] if k in A.index else pd.Series({'kind': 'reference', 'compartment': '', 'OR_adj|N1': np.nan, 'FDR_adj|N1': np.nan})
    r = dict(signature=k, kind=a_['kind'], compartment=a_['compartment'], TCGA_OR_N1=a_['OR_adj|N1'],
             TCGA_FDR_N1=a_['FDR_adj|N1'], GSE153659_genes=N153[k])
    for ep, y in y153.items():
        s = S153[k]
        r[f'GSE153659_AUROC_{ep}'] = roc_auc_score(y, s)
        if ep == 'N1': r['GSE153659_p_N1'] = stats.mannwhitneyu(s[y == 1], s[y == 0]).pvalue
    r['GSE60542_AUROC_N1'] = roc_auc_score(y60, S60[k])
    rows.append(r)
R = pd.DataFrame(rows).set_index('signature')
R = R.drop(index='Thyroid differentiation score (TCGA 2014)')
TDSrow = {c: roc_auc_score(y, S153['Thyroid differentiation score (TCGA 2014)']) for c, y in y153.items()}
TDSrow['GSE60542'] = roc_auc_score(y60, S60['Thyroid differentiation score (TCGA 2014)'])
print('TDS AUROC (N1 / gross ETE / GSE60542 N1):', {k: round(v, 3) for k, v in TDSrow.items()})
sig = R.TCGA_FDR_N1 < 0.05
sgn = np.sign(np.log(R.TCGA_OR_N1))
R['TCGA_direction'] = np.where(~sig, 'n.s.', np.where(sgn > 0, 'higher in N1', 'lower in N1'))
for c in ('GSE153659', 'GSE60542'):
    R[f'{c}_same_direction'] = np.where(sig, np.sign(R[f'{c}_AUROC_N1'] - 0.5) == sgn, np.nan)


# ---------------------------------------------------------------- cohort-level concordance (permutation)
def concord(S, y, keys, sg):
    """AUROC via ranks; permuted label matrices give the null for all signatures at once."""
    Rk = S[keys].rank().values; yv = y.values.astype(float); n1, n0 = yv.sum(), len(yv) - yv.sum()
    auc = lambda Y: (Y @ Rk - n1 * (n1 + 1) / 2) / (n1 * n0)
    a = auc(yv[None, :])[0]
    obs, frac = np.mean((a - 0.5) * sg), np.mean(np.sign(a - 0.5) == sg)
    P = np.array([rng.permutation(yv) for _ in range(NPERM)])
    null = ((auc(P) - 0.5) * sg).mean(1)
    return obs, frac, (1 + (null >= obs).sum()) / (NPERM + 1), (1 + (np.abs(null) >= abs(obs)).sum()) / (NPERM + 1)


keys = list(R.index[sig]); sg = sgn[sig].values
C = []
for name, S, y in (('GSE153659', S153, y153['N1']), ('GSE60542', S60, y60)):
    for subset, m in (('all TCGA-significant', np.ones(len(keys), bool)),
                      ('bulk pathways', R.loc[keys, 'kind'].eq('bulk pathway').values),
                      ('cell-restricted pathways', R.loc[keys, 'kind'].eq('cell-restricted pathway').values),
                      ('states only', R.loc[keys, 'kind'].eq('state').values),
                      ('malignant states', R.loc[keys, 'compartment'].eq('Malignant thyrocyte').values),
                      ('robust to stage/ETE/site in TCGA', (STG.reindex(keys) < 0.05).values),
                      ('TME states', (R.loc[keys, 'kind'].eq('state') & R.loc[keys, 'compartment'].ne('Malignant thyrocyte')).values)):
        kk = [k for k, b in zip(keys, m) if b]
        obs, frac, p, p2 = concord(S, y, kk, sg[m])
        C.append(dict(cohort=name, signatures=subset, n_signatures=len(kk), n_N1=int(y.sum()), n_N0=int((1 - y).sum()),
                      mean_signed_AUROC_shift=obs, fraction_same_direction=frac, p_same_direction=p, p_two_sided=p2))
C = pd.DataFrame(C)
R.to_csv(f'{OUT}/table_replication_per_signature.tsv', sep='\t')
C.to_csv(f'{OUT}/table_replication_concordance.tsv', sep='\t', index=False)
S153.to_csv(f'{OUT}/gse153659_signature_scores.tsv.gz', sep='\t')
tum.assign(N1=y153['N1'], gross_ETE=y153['Gross ETE']).to_csv(f'{OUT}/gse153659_tumour_annotation.tsv', sep='\t')
pd.set_option('display.width', 250)
print(C.round(3).to_string(index=False))
print(R[sig].sort_values('TCGA_OR_N1')[['compartment', 'TCGA_OR_N1', 'GSE153659_AUROC_N1', 'GSE153659_p_N1', 'GSE60542_AUROC_N1']].round(3).to_string())
