"""Per-state marker panel on the v3c state labels.

results/v3_states/annotation/panel_mean.tsv was built on the earlier v2 labels, so it has no row for
Myeloid_29 (Mast_KIT), which only exists in the curated v3c set. Rather than drop mast cells from
Fig. 3, the same panel is recomputed here against the labels the figures actually use.

Output: results/v5_states/panel_{mean,frac}_v3c.tsv
"""
import os
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V3, OUT = f'{ROOT}/data/processed/v3', f'{ROOT}/results/v5_states'
os.makedirs(OUT, exist_ok=True)
PANEL = list(dict.fromkeys(open(f'{ROOT}/scripts/state_annotation/state_annotation_panel.py').read()
                           .split("PANEL = '''")[1].split("'''")[0].split()))

A = ad.read_h5ad(f'{V3}/scrna_atlas_v2.h5ad', backed='r')
lab = pd.read_csv(f'{V3}/state_labels_v3c.tsv.gz', sep='\t', index_col=0)
lab = lab[lab.columns[0]].reindex(A.obs_names).astype(str)
genes = [g for g in PANEL if g in A.var_names]
print('panel genes', len(genes), '| missing', [g for g in PANEL if g not in A.var_names])
gi = np.array([A.var_names.get_loc(g) for g in genes])

states = sorted({s for s in lab.unique() if s not in ('nan', '', 'None')})
si = pd.Series(range(len(states)), index=states)
code = lab.map(si).fillna(-1).astype(int).values
tot = np.zeros((len(states), len(genes))); pos = np.zeros_like(tot); n = np.zeros(len(states))
CH = 50000
for a in range(0, A.n_obs, CH):
    b = min(a + CH, A.n_obs)
    c = code[a:b]
    keep = c >= 0
    if not keep.any(): continue
    X = A.X[a:b][:, gi]
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    X = X[keep]; cc = c[keep]
    np.add.at(tot, cc, X)
    np.add.at(pos, cc, (X > 0))
    np.add.at(n, cc, 1)
    print(f'  {b:>7}/{A.n_obs}', end='\r')
print()
mean = pd.DataFrame(tot / n[:, None], index=states, columns=genes)
frac = pd.DataFrame(pos / n[:, None], index=states, columns=genes)
mean.to_csv(f'{OUT}/panel_mean_v3c.tsv', sep='\t'); frac.to_csv(f'{OUT}/panel_frac_v3c.tsv', sep='\t')
pd.Series(n.astype(int), index=states, name='cells').to_csv(f'{OUT}/panel_n_v3c.tsv', sep='\t')
print('states', len(states), 'genes', len(genes), '| Myeloid_29 cells',
      int(n[si.get('Myeloid_29', -1)]) if 'Myeloid_29' in si.index else 'absent')
