"""Signature benchmarking: single-cell resolution against standard bulk pathways in TCGA.

A  Strength: invasion association of 66 bulk gene sets (Hallmark + curated) against 128 atlas
   signatures, same adjusted model as state_invasion_association (purity, age, sex, BRAF V600E,
   histology).
B  Cell of origin: each invasion-linked bulk pathway is split into compartment-specific gene parts
   (a gene is assigned to the atlas compartment with the highest mean if >= 1.5x the next, else
   'shared') and each part tested, which gives the compartment carrying the bulk signal and whether
   the parts disagree in direction.
C  Hidden heterogeneity: within each compartment, states going in opposite directions with invasion,
   against the compartment's total amount (generic lineage markers).
D  Unique information: likelihood-ratio test of adding an atlas state to (covariates + its closest
   bulk pathway) and to (covariates + top PCs of all 66 bulk pathways); and the reverse.

Output: results/v3_invasion/added_value/
"""
import os, sys, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.discovery_inputs import load_discovery_inputs, tcga_state_associations, score
D = load_discovery_inputs()
Et, COV, ENDP_T, S_t, SIG, CMP, KIND = D.Et, D.COV, D.ENDP_T, D.S_t, D.SIG, D.CMP, D.KIND
LIN, LS_t, OUT0 = D.LIN, D.LS_t, D.OUT
T = tcga_state_associations(D)
import json
GS = json.load(open(f'{ROOT}/data/processed/gene_sets_used.json'))
CM = pd.read_csv(f'{ROOT}/results/v3_fna/inputs/sc_compartment_means.tsv.gz', sep='\t', index_col=0)
OUT = f'{OUT0}/added_value'; os.makedirs(OUT, exist_ok=True)
EPS = ['N1', 'ETE']


def fit(y, X):
    d = pd.concat([y.rename('y'), X], axis=1).dropna()
    return sm.Logit(d.y, sm.add_constant(d.drop(columns='y'))).fit(disp=0, maxiter=200), d


def assoc(s, ep):
    f, d = fit(ENDP_T[ep], pd.concat([(s / s.std()).rename('score'), COV], axis=1))
    return np.exp(f.params['score']), f.pvalues['score']


# ---------------------------------------------------------------- A: bulk pathways
B_t = pd.DataFrame({k: score(Et, v)[0] for k, v in GS.items()})
rows = []
for k in GS:
    for ep in EPS:
        o, p = assoc(B_t[k], ep); rows.append(dict(signature=k, endpoint=ep, OR=o, p=p))
Bt = pd.DataFrame(rows)
for ep in EPS:
    m = Bt.endpoint == ep; Bt.loc[m, 'FDR'] = multipletests(Bt.loc[m, 'p'], method='fdr_bh')[1]
St = T[T.endpoint.isin(EPS)][['signature', 'endpoint', 'OR_adj', 'p_adj', 'FDR_adj']].rename(
    columns={'OR_adj': 'OR', 'p_adj': 'p', 'FDR_adj': 'FDR'})
St['kind'] = St.signature.map(KIND); Bt['kind'] = 'bulk pathway'
AB = pd.concat([St, Bt]); AB['abs_logOR'] = np.log(AB.OR).abs()
AB.to_csv(f'{OUT}/A_strength_states_vs_bulk.tsv', sep='\t', index=False)
print('A. Strength of association (adjusted OR per SD; |log OR|)')
for ep in EPS:
    d = AB[AB.endpoint == ep]
    print(f'  {ep}:', d.groupby('kind').apply(lambda x: pd.Series({
        'n': len(x), 'n_FDR<0.05': int((x.FDR < 0.05).sum()), 'median_|logOR|': round(x.abs_logOR.median(), 3),
        'top5_mean_|logOR|': round(x.abs_logOR.nlargest(5).mean(), 3), 'max_OR(or 1/OR)': round(np.exp(x.abs_logOR.max()), 2)})).to_string().replace('\n', '\n    '))
    print('   top bulk:', ', '.join(f'{r.signature} {r.OR:.2f}' for r in d[d.kind == 'bulk pathway'].nlargest(6, 'abs_logOR').itertuples()))
    print('   top states:', ', '.join(f'{r.signature} {r.OR:.2f}' for r in d[d.kind == 'state'].nlargest(6, 'abs_logOR').itertuples()))

# ---------------------------------------------------------------- B: cell-of-origin split of bulk pathways
CMc = CM.drop(columns=['Non-malignant thyrocyte'])  # malignant vs other lineages
top2 = np.sort(CMc.values, axis=1)[:, -2:]
owner = pd.Series(np.where((top2[:, 1] >= 1.5 * top2[:, 0]) & (top2[:, 1] > 0.05), CMc.columns[CMc.values.argmax(1)], 'shared'), index=CMc.index)
hit_bulk = Bt[(Bt.FDR < 0.05)].signature.unique()
brow = []
for k in hit_bulk:
    gg = [x for x in GS[k] if x in Et.columns and x in owner.index]
    parts = pd.Series(gg).groupby(owner.reindex(gg).values).apply(list)
    for comp, genes in parts.items():
        if len(genes) < 5: continue
        s = score(Et, genes)[0]
        for ep in EPS:
            o, p = assoc(s, ep)
            whole = Bt[(Bt.signature == k) & (Bt.endpoint == ep)].iloc[0]
            brow.append(dict(pathway=k, endpoint=ep, part=comp, n_genes=len(genes), OR_part=o, p_part=p,
                             OR_whole=whole.OR, FDR_whole=whole.FDR))
BP = pd.DataFrame(brow)
BP['FDR_part'] = multipletests(BP.p_part, method='fdr_bh')[1]
BP.to_csv(f'{OUT}/B_bulk_pathway_cell_of_origin.tsv', sep='\t', index=False)


def summarise_B(d):
    d = d[d.part != 'shared']
    sig = d[d.FDR_part < 0.05]
    up, dn = sig[sig.OR_part > 1].part.tolist(), sig[sig.OR_part < 1].part.tolist()
    return pd.Series({'whole_OR': round(d.OR_whole.iloc[0], 2) if len(d) else np.nan, 'n_parts': len(d),
                      'parts_up': ', '.join(up), 'parts_down': ', '.join(dn), 'opposing': bool(up and dn)})


BS = BP.groupby(['pathway', 'endpoint']).apply(summarise_B).reset_index()
BS.to_csv(f'{OUT}/B_summary.tsv', sep='\t', index=False)
print(f'\nB. {len(hit_bulk)} bulk pathways linked to N1/ETE; split by cell of origin:')
print(BS[BS.endpoint == 'N1'].to_string(index=False))
print('  pathways with parts in opposite directions (N1 or ETE):', BS[BS.opposing].pathway.unique().tolist())

# ---------------------------------------------------------------- C: opposite-direction states within compartments
crow = []
for c, gl in LIN.items():
    sts = [k for k in SIG if KIND[k] == 'state' and ({'TNK': 'T/NK'}.get(CMP[k], CMP[k]) == c)]
    if not sts: continue
    for ep in EPS:
        o, p = assoc(LS_t[c], ep)
        d = T[(T.endpoint == ep) & T.signature.isin(sts)]
        crow.append(dict(compartment=c, endpoint=ep, n_states=len(sts), compartment_amount_OR=round(o, 2), compartment_p=p,
                         states_up=int(((d.FDR_comp < 0.05) & (d.OR_comp > 1)).sum()),
                         states_down=int(((d.FDR_comp < 0.05) & (d.OR_comp < 1)).sum()),
                         up=', '.join(d[(d.FDR_comp < 0.05) & (d.OR_comp > 1)].signature.str.split(' ').str[0]),
                         down=', '.join(d[(d.FDR_comp < 0.05) & (d.OR_comp < 1)].signature.str.split(' ').str[0])))
C = pd.DataFrame(crow); C.to_csv(f'{OUT}/C_within_compartment.tsv', sep='\t', index=False)
print('\nC. Within-compartment heterogeneity (states FDR<0.05 beyond compartment amount):')
print(C.drop(columns=['compartment_p']).to_string(index=False))

# ---------------------------------------------------------------- D: unique information (LRT)
Zb = (B_t - B_t.mean()) / B_t.std()
ok = Zb.dropna().index
pcs = pd.DataFrame(np.linalg.svd(Zb.loc[ok].values, full_matrices=False)[0][:, :10], index=ok,
                   columns=[f'bPC{i}' for i in range(10)])
states = [k for k in SIG if KIND[k] == 'state']
Zs = (S_t[states] - S_t[states].mean()) / S_t[states].std()
spcs = pd.DataFrame(np.linalg.svd(Zs.loc[ok].values, full_matrices=False)[0][:, :10], index=ok,
                    columns=[f'sPC{i}' for i in range(10)])
ve_b = (np.linalg.svd(Zb.loc[ok].values, compute_uv=False) ** 2); ve_s = (np.linalg.svd(Zs.loc[ok].values, compute_uv=False) ** 2)
print(f'\nD. 10 PCs explain {ve_b[:10].sum() / ve_b.sum():.0%} of bulk-pathway variance, {ve_s[:10].sum() / ve_s.sum():.0%} of state variance')


def lrt(y, base, add):
    f0, d0 = fit(y, base)
    f1, d1 = fit(y, pd.concat([base, add], axis=1).loc[d0.index])
    return stats.chi2.sf(2 * (f1.llf - f0.llf), add.shape[1] if add.ndim > 1 else 1)


drow = []
for ep in EPS:
    y = ENDP_T[ep]
    for k in states:
        s = (S_t[k] / S_t[k].std()).rename('x')
        r = Zb.loc[ok].corrwith(S_t.loc[ok, k]).abs()
        near = r.idxmax()
        drow.append(dict(kind='state beyond bulk', signature=k, endpoint=ep, closest=near, r_closest=r.max(),
                         p_vs_closest=lrt(y, pd.concat([COV, Zb[near].rename('b')], axis=1), s),
                         p_vs_bulkPCs=lrt(y, pd.concat([COV, pcs], axis=1), s)))
    for k in GS:
        s = (B_t[k] / B_t[k].std()).rename('x')
        r = Zs.loc[ok].corrwith(B_t.loc[ok, k]).abs()
        near = r.idxmax()
        drow.append(dict(kind='bulk beyond states', signature=k, endpoint=ep, closest=near, r_closest=r.max(),
                         p_vs_closest=lrt(y, pd.concat([COV, Zs[near].rename('b')], axis=1), s),
                         p_vs_bulkPCs=lrt(y, pd.concat([COV, spcs], axis=1), s)))
D = pd.DataFrame(drow)
for (kd, ep), d in D.groupby(['kind', 'endpoint']):
    for c in ('p_vs_closest', 'p_vs_bulkPCs'):
        D.loc[d.index, c.replace('p_', 'FDR_')] = multipletests(d[c], method='fdr_bh')[1]
D = D.rename(columns={'p_vs_bulkPCs': 'p_vs_otherPCs', 'FDR_vs_bulkPCs': 'FDR_vs_otherPCs'})
D.to_csv(f'{OUT}/D_unique_information.tsv', sep='\t', index=False)
print('   n signatures adding information (FDR<0.05):')
print(D.groupby(['kind', 'endpoint']).apply(lambda x: pd.Series({'n': len(x), 'beyond_closest': int((x.FDR_vs_closest < 0.05).sum()),
      'beyond_10PCs_of_other_set': int((x.FDR_vs_otherPCs < 0.05).sum())})).to_string())
print('   states adding beyond all bulk pathways (10 PCs):')
x = D[(D.kind == 'state beyond bulk') & (D.FDR_vs_otherPCs < 0.05)].sort_values('p_vs_otherPCs')
print(x[['signature', 'endpoint', 'closest', 'r_closest', 'FDR_vs_closest', 'FDR_vs_otherPCs']].round(4).to_string(index=False))

# ---------------------------------------------------------------- figure: B for the main bulk pathways
show = BS[(BS.endpoint == 'N1')].pathway.tolist()
sub = BP[(BP.endpoint == 'N1') & BP.pathway.isin(show) & (BP.part != 'shared')]
comps = sorted(sub.part.unique()); paths = sorted(show, key=lambda k: -Bt[(Bt.signature == k) & (Bt.endpoint == 'N1')].OR.iloc[0])
M = sub.pivot_table(index='pathway', columns='part', values='OR_part').reindex(index=paths, columns=comps)
F = sub.pivot_table(index='pathway', columns='part', values='FDR_part').reindex(index=paths, columns=comps)
W = Bt[Bt.endpoint == 'N1'].set_index('signature').OR.reindex(paths)
fig, ax = plt.subplots(figsize=(1.0 * len(comps) + 4.5, 0.32 * len(paths) + 1.8))
L = np.log2(M.values.astype(float)); v = np.nanmax(np.abs(L)) if np.isfinite(L).any() else 1
im = ax.imshow(L, cmap='RdBu_r', vmin=-v, vmax=v, aspect='auto')
for i in range(len(paths)):
    for j in range(len(comps)):
        if np.isfinite(L[i, j]) and F.values[i, j] < 0.05: ax.text(j, i, '*', ha='center', va='center', fontsize=10)
ax.set_xticks(range(len(comps))); ax.set_xticklabels(comps, rotation=45, ha='right', fontsize=8)
ax.set_yticks(range(len(paths))); ax.set_yticklabels([f'{p}  (whole OR {W[p]:.2f})' for p in paths], fontsize=7)
plt.colorbar(im, ax=ax, label='log2 adjusted OR for N1 (gene part)', shrink=0.6)
ax.set_title('Which cells carry each invasion-linked bulk pathway (TCGA N1)\n* FDR<0.05; blank = <5 genes in that cell type', fontsize=9)
plt.tight_layout(); plt.savefig(f'{OUT}/fig6_bulk_pathway_cell_of_origin.png', dpi=200); plt.close()
print('done ->', OUT)
