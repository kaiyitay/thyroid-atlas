"""Statistical power of the two external cohorts to evaluate a nodal association.

Non-replication in a cohort of undemonstrated power is not evidence against an association, so these
cohorts are reported as a suitability table rather than as a replication test. Three things are
asked of each.

  1. Positive control. The BRAF-like subtype score is an established predictor of nodal metastasis
     in papillary thyroid carcinoma and owes nothing to this atlas. If it fails in a cohort, the
     failure of the atlas signatures there is uninformative about the atlas.
  2. Does the scoring transfer? The state-to-subtype correlation structure over all 103 states is a
     property of the signatures, not of the nodal labels. If it is preserved, the scores are
     computed on the external data as intended and any failure lies in the nodal contrast.
  3. Is the control arm comparable? A node-negative arm that is itself locally invasive already
     carries the phenotype the signatures measure, which flattens the contrast.

Output: results/v5_cohort_suitability/table_cohort_suitability.tsv
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f'{ROOT}/results/v5_cohort_suitability'
os.makedirs(OUT, exist_ok=True)

SB = pd.read_csv(f'{ROOT}/results/v4_replication/table_subtype_vs_nodal_by_cohort.tsv', sep='\t').set_index('cohort')
RS = pd.read_csv(f'{ROOT}/results/v5_replication_primary/table_harmonised_summary.tsv', sep='\t').set_index('cohort')
CC = pd.read_csv(f'{ROOT}/results/v4_replication/table_state_subtype_correlation_by_cohort.tsv', sep='\t')

# ---- composition of each cohort's node-negative arm
from utils import tcga_data as C
_E, clin = C.load_tcga()
nod, _info = C.nodal_endpoints(clin)
ete = C.ete_endpoints(clin)
pT = clin.AJCC_TUMOR_PATHOLOGIC_PT.fillna('').astype(str)
pT34 = pT.str.match(r'T[34]').astype(float).where(pT != '')
y = nod['N1_strict'].dropna()
t = pd.DataFrame({'N1': y, 'pT34': pT34.reindex(y.index), 'ETE': ete['ETE'].reindex(y.index)}).dropna()

g = pd.read_csv(f'{ROOT}/results/v3_invasion/bulk_cohorts/gse60542_primary_cohort.tsv', sep='\t', index_col=0)
a = pd.read_csv(f'{ROOT}/results/v3_invasion/replication/gse153659_tumour_annotation.tsv', sep='\t')

COMP = {
    'TCGA (N1_strict)': (100 * t[t.N1 == 0].pT34.mean(), 100 * t[t.N1 == 0].ETE.mean()),
    'GSE60542':         (100 * g[g.N1 == 0].pT3_4.mean(), 100 * g[g.N1 == 0].ETE.mean()),
    'GSE153659':        (np.nan, 100 * a[a.N1 == 0].gross_ETE.mean()),   # only gross ETE recorded
}

rows = []
for c in ['TCGA (N1_strict)', 'GSE60542', 'GSE153659']:
    rho = (stats.spearmanr(CC[['TCGA', c]].dropna().TCGA, CC[['TCGA', c]].dropna()[c])[0]
           if c in CC.columns else np.nan)
    p34, pete = COMP[c]
    rows.append(dict(
        cohort=c, n=int(SB.n[c]), n_node_positive=int(SB.n_N1[c]),
        control_BRAF_like_AUROC=round(float(SB.AUROC_subtype_for_N1[c]), 3),
        control_p=float(SB.p_mannwhitney[c]),
        control_detects_nodal_status=bool(SB.AUROC_subtype_for_N1[c] > 0.5 and SB.p_mannwhitney[c] < 0.05),
        atlas_mean_signed_AUROC_shift=round(float(RS.mean_signed_AUROC_shift[c]), 3),
        atlas_signatures_concordant_of_43=int(round(RS.frac_same_direction[c] * 43)),
        state_subtype_structure_rho_vs_TCGA=round(float(rho), 2) if rho == rho else np.nan,
        pct_pT3_4_in_node_negative_arm=round(p34, 0) if p34 == p34 else np.nan,
        pct_ETE_in_node_negative_arm=round(pete, 0)))

S = pd.DataFrame(rows)
S.to_csv(f'{OUT}/table_cohort_suitability.tsv', sep='\t', index=False)
print(S.to_string(index=False))
print(f'\nwrote {OUT}/table_cohort_suitability.tsv')
