"""The coordinated malignant, stromal and immune programmes behind subtype-associated variation.

Whether the BRAF-like axis is a malignant-cell phenomenon the microenvironment merely follows
because BRAF-like tumours contain more tumour cells, or whether programmes in several compartments
track the axis together, cannot be separated in bulk expression.

F1  Co-variation modules. The 103 state scores are clustered on their patient-to-patient
    correlation in TCGA and each module related to the subtype axis, which asks whether
    subtype-associated variation is one coordinated axis or several independent ones.
F2  Microenvironmental coupling against tumour content. For every non-malignant state, the
    state-subtype correlation is recomputed as a partial correlation adjusting for ABSOLUTE purity
    and for the overall malignant-programme score. Coupling surviving both is not explained by how
    much tumour is present.
F3  Coordination within patients. In the atlas, per-patient state abundances are computed inside
    each compartment, so a compartment's abundances sum to one and cannot be driven by shifts in
    overall composition, and malignant programmes are correlated with microenvironmental ones across
    patients.

Output: results/v4_coordination/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, fdr, FastScorer

OUT = f'{ROOT}/results/v4_coordination'
os.makedirs(OUT, exist_ok=True)
T = TCGA()
F = FastScorer(T.Et)

pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUB = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(T.Et.index)
POP = T.population('N1_strict', SUB.rename('subtype'))
ann = pd.read_csv(f'{ROOT}/results/v3_states/annotation/state_annotation.tsv', sep='\t',
                  keep_default_na=False).set_index('state')
sid = lambda k: k.split(' ')[0]
GROUP = {k: ('Malignant' if T.cmp[k] == 'Malignant thyrocyte'
             else 'Stromal' if T.cmp[k] in ('Fibroblast', 'Pericyte/SMC')
             else 'Endothelial' if T.cmp[k] == 'Endothelial' else 'Immune') for k in T.states}

S = pd.DataFrame({k: F.score(F.cols(T.sigs[k])) for k in T.states}, index=F.index).reindex(POP)
sub = SUB.reindex(POP)

# ---------------------------------------------------------------- F1. co-variation modules
# The module count is NOT chosen here. It is selected in module_count_selection.py on the structure of
# this same correlation matrix alone - silhouette width and a 1,000-fold patient bootstrap - with the
# subtype axis deliberately excluded from the criterion, so that the module-subtype correlations below
# cannot be circular. Of k = 2..12, only k = 2 met the pre-stated rule (every module at Hennig
# clusterwise Jaccard >= 0.75, median bootstrap ARI >= 0.70, no module under 3 states), and k = 2 also
# had the highest silhouette of the range. The earlier k = 4 came from a loop that stopped at the first
# value the tree could produce; it has the LOWEST silhouette of k = 2..12 (0.305) and its 11-state
# module reaches a Jaccard of only 0.58, so it is not reported as a partition.
NMOD = 2
R = S.corr(method='spearman')
Z = hierarchy.linkage(squareform((1 - R).values, checks=False), method='average')
lab = hierarchy.fcluster(Z, NMOD, criterion='maxclust')
assert len(set(lab)) == NMOD, f'tree yielded {len(set(lab))} clusters, not {NMOD}'
MOD = pd.Series(lab, index=R.index, name='module')
rows = []
for m, ks in MOD.groupby(MOD).groups.items():
    ks = list(ks)
    mod_score = S[ks].apply(lambda c: (c - c.mean()) / c.std()).mean(1)
    r = stats.spearmanr(mod_score, sub, nan_policy='omit')
    comp = pd.Series([GROUP[k] for k in ks]).value_counts()
    rows.append(dict(module=int(m), n_states=len(ks),
                     malignant=int(comp.get('Malignant', 0)), stromal=int(comp.get('Stromal', 0)),
                     immune=int(comp.get('Immune', 0)), endothelial=int(comp.get('Endothelial', 0)),
                     mean_within_module_r=float(R.loc[ks, ks].values[np.triu_indices(len(ks), 1)].mean())
                     if len(ks) > 1 else np.nan,
                     rho_with_subtype=float(r[0]), p=float(r[1]),
                     example_states='; '.join(ann.label.get(sid(k), sid(k)) for k in ks[:4])))
MODS = pd.DataFrame(rows).sort_values('rho_with_subtype')
MODS.to_csv(f'{OUT}/table_covariation_modules.tsv', sep='\t', index=False)
MOD.rename('module').to_frame().assign(compartment=[T.cmp[k] for k in MOD.index],
                                       group=[GROUP[k] for k in MOD.index]).to_csv(
    f'{OUT}/table_state_module_assignment.tsv', sep='\t')
print(f'=== F1. co-variation modules of the 103 states in TCGA (n={len(POP)}) ===')
print(MODS.round(3).to_string(index=False))
mixed = MODS[(MODS.malignant > 0) & ((MODS.stromal + MODS.immune + MODS.endothelial) > 0)]
print(f'\nmodules containing both malignant and non-malignant states: {len(mixed)} of {len(MODS)}')

# ---------------------------------------------------------------- F2. partial correlations
purity = T.cl.PURITY.reindex(POP) if 'PURITY' in T.cl.columns else pd.Series(np.nan, index=POP)
if purity.isna().all():
    purity = T.COV.purity.reindex(POP) if 'purity' in T.COV.columns else purity
malscore = S[[k for k in T.states if GROUP[k] == 'Malignant']].apply(
    lambda c: (c - c.mean()) / c.std()).mean(1).rename('malignant_programme')


def partial_spearman(a, b, covs):
    """Spearman of a and b after removing the linear effect of covs on their ranks."""
    d = pd.concat([a.rename('a'), b.rename('b')] + [c.rename(f'c{i}') for i, c in enumerate(covs)],
                  axis=1).dropna()
    if len(d) < 20:
        return np.nan
    Rk = d.rank()
    X = np.column_stack([np.ones(len(d))] + [Rk[f'c{i}'].values for i in range(len(covs))])
    ra = Rk.a.values - X @ np.linalg.lstsq(X, Rk.a.values, rcond=None)[0]
    rb = Rk.b.values - X @ np.linalg.lstsq(X, Rk.b.values, rcond=None)[0]
    return float(stats.pearsonr(ra, rb)[0])


rows = []
for k in T.states:
    if GROUP[k] == 'Malignant':
        continue
    raw = stats.spearmanr(S[k], sub, nan_policy='omit')[0]
    rows.append(dict(state=k, label=ann.label.get(sid(k), sid(k)), compartment=T.cmp[k],
                     group=GROUP[k], rho_raw=float(raw),
                     rho_adj_purity=partial_spearman(S[k], sub, [purity]),
                     rho_adj_malignant=partial_spearman(S[k], sub, [malscore]),
                     rho_adj_both=partial_spearman(S[k], sub, [purity, malscore])))
P = pd.DataFrame(rows)
P['retained_pct'] = (100 * P.rho_adj_both / P.rho_raw).round(1)
P.to_csv(f'{OUT}/table_tme_partial_correlations.tsv', sep='\t', index=False)
print('\n=== F2. does microenvironmental coupling to subtype survive adjustment for tumour content? ===')
summ = P.groupby('group').agg(n=('state', 'size'), median_rho_raw=('rho_raw', 'median'),
                              median_rho_adj_purity=('rho_adj_purity', 'median'),
                              median_rho_adj_malignant=('rho_adj_malignant', 'median'),
                              median_rho_adj_both=('rho_adj_both', 'median')).reset_index()
print(summ.round(3).to_string(index=False))
strong = P[P.rho_adj_both.abs() >= 0.2].sort_values('rho_adj_both')
print(f'\nnon-malignant states retaining |partial rho| >= 0.2 after adjusting for purity and the '
      f'malignant programme: {len(strong)} of {len(P)}')
print(strong[['label', 'compartment', 'rho_raw', 'rho_adj_both', 'retained_pct']].head(14)
      .to_string(index=False))

# ---------------------------------------------------------------- F3. coordination within patients
cells = pd.read_parquet(f'{ROOT}/results/v3_figures/data/cells.parquet',
                        columns=['patient', 'state', 'compartment', 'tissue', 'treated'])
cells = cells[(~cells.treated.astype(bool)) & (cells.tissue == 'primary') & cells.state.notna()]
cells['state'] = cells.state.astype(str)
NMAP = {sid(k): k for k in T.states}
cells = cells[cells.state.isin(NMAP)]
cells['group'] = cells.state.map(lambda s: GROUP[NMAP[s]])
cnt = cells.groupby(['patient', 'group', 'state']).size().rename('n').reset_index()
tot = cells.groupby(['patient', 'group']).size().rename('tot').reset_index()
cnt = cnt.merge(tot, on=['patient', 'group'])
cnt['frac'] = cnt.n / cnt.tot
# a patient contributes a compartment only with enough cells in it to estimate composition
cnt = cnt[cnt.tot >= 50]
AB = cnt.pivot_table(index='patient', columns='state', values='frac')
keep = AB.columns[AB.notna().sum() >= 10]
AB = AB[keep]
print(f'\n=== F3. within-patient coordination in the atlas ===')
print(f'patients with >= 50 cells in a compartment: {AB.shape[0]}; states with >= 10 patients: '
      f'{AB.shape[1]} (abundances are within-compartment, so they cannot follow overall composition)')
gm = {s: GROUP[NMAP[s]] for s in AB.columns}
pairs = []
for a in AB.columns:
    for b in AB.columns:
        if a >= b or gm[a] == gm[b]:
            continue
        d = AB[[a, b]].dropna()
        if len(d) < 10:
            continue
        r = stats.spearmanr(d[a], d[b])
        pairs.append(dict(state_a=ann.label.get(a, a), group_a=gm[a],
                          state_b=ann.label.get(b, b), group_b=gm[b],
                          n_patients=len(d), rho=float(r[0]), p=float(r[1])))
PR = pd.DataFrame(pairs)
if len(PR):
    PR['FDR'] = fdr(PR.p)
    PR = PR.sort_values('rho')
    PR.to_csv(f'{OUT}/table_cross_compartment_pairs.tsv', sep='\t', index=False)
    # the pair list keeps each pair once, so normalise the group labels before summarising
    gkey = PR[['group_a', 'group_b']].apply(lambda r: ' - '.join(sorted(r)), axis=1)
    gp = PR.groupby(gkey).agg(
        n_pairs=('rho', 'size'), median_rho=('rho', 'median'),
        n_FDR05=('FDR', lambda s: int((s < 0.05).sum()))).reset_index(names='compartment_pair')
    print('\ncross-compartment abundance pairs:')
    print(gp.round(3).to_string(index=False))
    print(f'\ntotal pairs {len(PR)}; significant at FDR < 0.05: {int((PR.FDR < 0.05).sum())} '
          f'({100 * (PR.FDR < 0.05).mean():.1f}%)')
    print('\nstrongest malignant-microenvironment couplings:')
    mm = PR[((PR.group_a == 'Malignant') | (PR.group_b == 'Malignant')) & (PR.FDR < 0.05)]
    print(pd.concat([mm.head(6), mm.tail(6)])[
        ['state_a', 'group_a', 'state_b', 'group_b', 'n_patients', 'rho', 'FDR']].round(4)
        .to_string(index=False))

json.dump(dict(n_tcga=len(POP), modules=MODS.round(4).to_dict('records'),
               modules_with_malignant_and_non_malignant=int(len(mixed)),
               tme_partial_summary=summ.round(4).to_dict('records'),
               n_tme_states_retaining_rho_0_2=int(len(strong)),
               atlas_patients=int(AB.shape[0]), atlas_states=int(AB.shape[1]),
               cross_compartment_pairs=int(len(PR)),
               cross_compartment_significant=int((PR.FDR < 0.05).sum()) if len(PR) else 0),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary written ===')
