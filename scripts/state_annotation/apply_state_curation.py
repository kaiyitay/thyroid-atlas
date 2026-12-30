"""Apply the post-hoc state curation (results/v3_states/annotation/state_curation.tsv) without re-clustering.

  exclude    -> state kept in the label file for traceability but tier set to 'excluded (curation)';
                not tracked in any downstream analysis (same treatment as low-quality states)
  relineage  -> cells relabelled to new_state; markers recomputed against the new host compartment
                (same Wilcoxon rule as derive_cell_states: padj < 0.01, log2FC > 0.5, >= 20% expressing, stress/bad genes excluded)
Writes
  data/processed/v3/state_labels_v3c.tsv.gz         labels with column state_v2 curated (same format as v2 labels)
  results/v3_states/annotation/state_tiers_curated.tsv
  results/v3_states/state_markers_v3c.json
"""
import os, sys, json, warnings
import numpy as np, pandas as pd, scanpy as sc
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.gene_lists import EXCLUDED_PATTERN, SEX, STRESS
V3, S3 = f'{ROOT}/data/processed/v3', f'{ROOT}/results/v3_states'
CUR = pd.read_csv(f'{S3}/annotation/state_curation.tsv', sep='\t', keep_default_na=False).set_index('state')
lab = pd.read_csv(f'{V3}/state_labels_v2.tsv.gz', sep='\t', index_col=0)
MK = json.load(open(f'{S3}/state_markers_v2.json'))
comps = ['Malignant', 'Malignant_ATC', 'TNK', 'Myeloid', 'B', 'Stroma', 'Endothelial']
T = pd.concat([pd.read_csv(f'{S3}/table_states_{c}.tsv', sep='\t').assign(comp=c) for c in comps]).set_index('state')
T = T[['comp', 'n_cells', 'tier']].rename(columns={'tier': 'tier_original'}); T['tier'] = T.tier_original; T['curation'] = ''

st = lab.state_v2.astype(str)
for s, r in CUR.iterrows():
    if r.action == 'exclude':
        T.loc[s, 'tier'] = 'excluded (curation)'; T.loc[s, 'curation'] = r.reason
    elif r.action == 'relineage':
        ns = r.new_state; st[st == s] = ns
        T.loc[ns] = dict(comp=ns.rsplit('_', 1)[0], n_cells=int((st == ns).sum()), tier_original=T.loc[s, 'tier_original'],
                         tier=T.loc[s, 'tier'], curation=f'from {s}: {r.reason}')
        T.loc[s, 'tier'] = f'moved to {ns}'; T.loc[s, 'curation'] = r.reason
lab['state_v2_original'] = lab.state_v2; lab['state_v2'] = st
lab.to_csv(f'{V3}/state_labels_v3c.tsv.gz', sep='\t')
T.to_csv(f'{S3}/annotation/state_tiers_curated.tsv', sep='\t')
print(T.tier.value_counts().to_string())

# ---- recompute markers for relineaged states
A = sc.read_h5ad(f'{V3}/scrna_atlas_v2.h5ad', backed='r')
BAD = set(A.var_names[A.var_names.str.match(EXCLUDED_PATTERN)
                      | A.var_names.isin(SEX) | A.var_names.isin(STRESS)])
MK3 = {k: v for k, v in MK.items() if k not in CUR.index[CUR.action == 'relineage']}
rng = np.random.default_rng(0)
for s, r in CUR[CUR.action == 'relineage'].iterrows():
    ns = r.new_state; host = ns.rsplit('_', 1)[0]
    good = T.index[(T.comp == host) & T.tier.isin(['robust', 'provisional']) & (T.index != ns)]
    cells_s = st.index[st == ns]; pool = st.index[st.isin(good)]
    pool = rng.choice(pool, size=min(20000, len(pool)), replace=False)
    idx = np.sort(A.obs_names.get_indexer(np.concatenate([cells_s, pool])))
    a = A[idx].to_memory(); a.obs['g'] = np.where(a.obs_names.isin(cells_s), 'target', 'rest')
    sc.tl.rank_genes_groups(a, 'g', groups=['target'], reference='rest', method='wilcoxon', n_genes=300, pts=True)
    df = sc.get.rank_genes_groups_df(a, 'target')
    df = df[(df.pvals_adj < 0.01) & (df.logfoldchanges > 0.5) & ~df.names.isin(BAD) & (df.pct_nz_group >= 0.2)]
    MK3[ns] = df.names.head(25).tolist(); print(ns, len(cells_s), MK3[ns][:12])
json.dump(MK3, open(f'{S3}/state_markers_v3c.json', 'w'), indent=1)
