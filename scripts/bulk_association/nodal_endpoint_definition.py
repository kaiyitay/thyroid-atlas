"""The nodal endpoint: definitions, patient flow, and selection under the stricter endpoint.

The original analysis called every pN0 patient node-negative, including 62 in whom the
clinical record shows no nodal examination. This script:
  A  resolves what those 62 records mean (documented 'no nodes examined' vs unrecorded);
  B  reports the complete patient flow and denominator for every nodal definition;
  C  compares the N0 patients with and without a documented examination on age, sex, pT, histology,
     purity, driver class, thyroid differentiation and transcriptional subtype, so that any selection
     introduced by the stricter endpoint is visible;
  D  reports nodal-positivity rates by examined-node count, to show the detection gradient.

Both definitions are carried forward: 'N1' (original, preserved) and 'N1_strict' (primary from here on).

Output: results/v4_nodal/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT

OUT = f'{ROOT}/results/v4_nodal'
os.makedirs(OUT, exist_ok=True)
T = TCGA()
cl, info = T.cl, T.nodal_info

# ---------------------------------------------------------------- A. what the 62 records mean
print('=== A. the N0 arm ===')
comp = info.n0_class.value_counts()
print(comp.to_string())
n_doc_no = int((info.n0_class == 'N0, documented no nodes examined').sum())
n_unrec = int((info.n0_class == 'N0, examination not recorded').sum())
print(f'\n62 = {n_doc_no} documented "no nodes examined" + {n_unrec} with the field unrecorded')
print('LYMPH_NODE_EXAMINED_COUNT is never 0 when recorded, so zero examination is encoded by the '
      'YES/NO flag, not by a count of 0.')
print('LYMPH_NODES_EXAMINED_HE_COUNT is the number of POSITIVE nodes, not the number examined '
      f'(pN0 median {info[info.pN == "N0"].n_positive_he.median():.0f}, '
      f'pN1a median {info[info.pN == "N1a"].n_positive_he.median():.0f}, '
      f'pN1b median {info[info.pN == "N1b"].n_positive_he.median():.0f}).')
print('Clinical (cN) stage is not distributed in the cBioPortal THCA clinical file; '
      'all analyses therefore use pathological N.')
# records that contradict themselves
contra = info[(info.pN.str.match('N1')) & (info.examined_flag == 'NO')]
print(f'\ninternally inconsistent records (pN1 with examined flag = NO): {len(contra)}')

# ---------------------------------------------------------------- B. patient flow
n_file = len(pd.read_csv(f'{ROOT}/data/raw/TCGA_THCA/cbio_thca_tcga_patient.tsv', sep='\t', index_col=0))
flow = [dict(step='patients in cBioPortal clinical file', n=n_file),
        dict(step='with a primary-tumour expression profile', n=len(T.Et))]
for k, y in T.nodal.items():
    yy = y.reindex(T.Et.index).dropna()
    pop = T.population(k)
    flow.append(dict(step=f'endpoint {k}: with nodal status', n=len(yy),
                     n_N1=int(yy.sum()), n_N0=int((yy == 0).sum())))
    flow.append(dict(step=f'endpoint {k}: complete covariate cases (analysis set)', n=len(pop),
                     n_N1=int(y.reindex(pop).sum()), n_N0=int((y.reindex(pop) == 0).sum())))
for k, y in T.ete.items():
    pop = T.population(k)
    flow.append(dict(step=f'endpoint {k}: complete covariate cases (analysis set)', n=len(pop),
                     n_N1=int(y.reindex(pop).sum()), n_N0=int((y.reindex(pop) == 0).sum())))
FLOW = pd.DataFrame(flow)
FLOW.to_csv(f'{OUT}/table_patient_flow.tsv', sep='\t', index=False)
print('\n=== B. patient flow and denominators ===')
print(FLOW.to_string(index=False))

# ---------------------------------------------------------------- C. selection by the strict endpoint
rbrs = None
rp = f'{ROOT}/results/v3_invasion/brs/rbrs_per_patient.tsv'
if os.path.exists(rp):
    rbrs = pd.read_csv(rp, sep='\t', index_col=0)['rBRS']

n0 = info[info.pN == 'N0'].copy()
n0['documented'] = n0.n0_class == 'N0, nodes examined'
pT = cl.AJCC_TUMOR_PATHOLOGIC_PT.fillna('')
feat = pd.DataFrame({
    'age': cl.AGE.astype(float),
    'male': (cl.SEX == 'Male').astype(float),
    'pT3_4': pT.str.match(r'T[34]').astype(float).where(pT != ''),
    'nonclassical': (~cl.HISTOLOGICAL_DIAGNOSIS.fillna('').str.contains('Classical')).astype(float),
    'purity': T.COV.purity,
    'BRAF_V600E': T.COV.BRAF,
    'RAS_hotspot': [1.0 if p in T.ras else 0.0 for p in cl.index],
    'ETE_any': cl.EXTRATHYROIDAL_EXTENSION.notna().astype(float).where(pT != ''),
    'TDS': T.TDS.reindex(cl.index),
}, index=cl.index)
if rbrs is not None:
    feat['rBRS'] = rbrs.reindex(cl.index)

rows = []
for c in feat.columns:
    a = feat.loc[n0.index[n0.documented], c].dropna()
    b = feat.loc[n0.index[~n0.documented], c].dropna()
    if len(a) < 5 or len(b) < 5:
        continue
    binary = set(pd.concat([a, b]).unique()) <= {0.0, 1.0}
    if binary:
        tab = [[int(a.sum()), int(len(a) - a.sum())], [int(b.sum()), int(len(b) - b.sum())]]
        p = stats.fisher_exact(tab)[1]
        test = 'Fisher'
    else:
        p = stats.mannwhitneyu(a, b).pvalue
        test = 'Mann-Whitney'
    rows.append(dict(feature=c, n_examined=len(a), n_not_examined=len(b),
                     mean_examined=a.mean(), mean_not_examined=b.mean(),
                     difference=a.mean() - b.mean(), test=test, p=p))
SEL = pd.DataFrame(rows)
SEL['FDR'] = np.nan
if len(SEL):
    from utils.tcga_data import fdr
    SEL['FDR'] = fdr(SEL.p)
SEL.to_csv(f'{OUT}/table_n0_selection.tsv', sep='\t', index=False)
print('\n=== C. N0 patients with vs without a documented nodal examination ===')
print(SEL.round(4).to_string(index=False))

# ---------------------------------------------------------------- D. detection gradient
grad = []
for lo, hi, lab in [(1, 2, '1-2'), (3, 5, '3-5'), (6, 10, '6-10'), (11, 10000, '>=11')]:
    m = (info.n_examined >= lo) & (info.n_examined <= hi)
    sub = info[m]
    grad.append(dict(examined_nodes=lab, n=len(sub),
                     n_pN1=int(sub.pN.str.match('N1').sum()),
                     pct_pN1=100 * sub.pN.str.match('N1').mean()))
m = info.n_examined.isna() & (info.pN == 'N0')
grad.append(dict(examined_nodes='none/unrecorded (pN0)', n=int(m.sum()), n_pN1=0, pct_pN1=0.0))
GRAD = pd.DataFrame(grad)
GRAD.to_csv(f'{OUT}/table_detection_gradient.tsv', sep='\t', index=False)
print('\n=== D. nodal positivity by number of nodes examined ===')
print(GRAD.round(1).to_string(index=False))

summary = dict(
    n_clinical_file=n_file, n_with_expression=len(T.Et),
    n0_total=int((info.pN == 'N0').sum()),
    n0_documented_examination=int((info.n0_class == 'N0, nodes examined').sum()),
    n0_documented_no_examination=n_doc_no, n0_examination_unrecorded=n_unrec,
    n0_without_documentation=n_doc_no + n_unrec,
    inconsistent_pN1_examined_no=int(len(contra)),
    denominators={k: dict(with_status=int(T.nodal[k].reindex(T.Et.index).notna().sum()),
                          analysis_set=int(len(T.population(k))),
                          n_N1=int(T.nodal[k].reindex(T.population(k)).sum()))
                  for k in T.nodal},
    ete_denominators={k: dict(analysis_set=int(len(T.population(k))),
                              n_pos=int(T.ete[k].reindex(T.population(k)).sum())) for k in T.ete},
    n0_selection_features_tested=int(len(SEL)),
    n0_selection_significant_FDR05=int((SEL.FDR < 0.05).sum()) if len(SEL) else 0,
)
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary ===')
print(json.dumps(summary, indent=1))
