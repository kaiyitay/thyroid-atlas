"""Specificity of the cross-compartment coordination to PTC, against atlas-wide heterogeneity.

coordinated_programmes restricts the analysis to untreated primary samples, so treatment and
metastatic site are not driving it. Two sources of variation it does not remove:

  * HISTOLOGY. Of the 60 untreated primary patients, 45 are PTC and 15 anaplastic. A correlation
    between two states can therefore arise because both differ between PTC and ATC, which is
    between-disease variation rather than coordination within a tumour type.
  * DATASET. Ten datasets contribute, with their own dissociation and sampling protocols, so a pair
    of states can co-vary because both respond to protocol.

Three analyses on the same abundance matrix: the reported analysis, the same restricted to untreated
primary PTC, and the PTC analysis with dataset partialled out. Dataset is removed by regressing the
rank of each state's abundance on dataset indicators and correlating the residuals, which is the
Spearman partial correlation given dataset. Abundances are computed WITHIN each compartment, as in
coordinated_programmes, so they cannot follow overall composition.

Output: results/v5_coordination/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, SEED, fdr

OUT = f'{ROOT}/results/v5_coordination'
os.makedirs(OUT, exist_ok=True)
T = TCGA()
sid = lambda k: k.split(' ')[0]

ann = pd.read_csv(f'{ROOT}/results/v3_states/annotation/state_annotation.tsv', sep='\t',
                  keep_default_na=False).set_index('state')
GROUP = {}
for k in T.states:
    c = T.cmp[k]
    GROUP[k] = ('Malignant' if c == 'Malignant thyrocyte'
                else 'Stromal' if c in ('Fibroblast', 'Pericyte/SMC')
                else 'Endothelial' if c == 'Endothelial'
                else 'Immune')

cells = pd.read_parquet(f'{ROOT}/results/v3_figures/data/cells.parquet',
                        columns=['dataset', 'patient', 'state', 'compartment', 'tissue',
                                 'condition', 'treated'])
cells = cells[(~cells.treated.astype(bool)) & (cells.tissue == 'primary') & cells.state.notna()]
NMAP = {sid(k): k for k in T.states}
cells = cells[cells.state.astype(str).isin(NMAP)]
cells['state'] = cells.state.astype(str)
cells['group'] = cells.state.map(lambda s: GROUP[NMAP[s]])
print('untreated primary patients by histology:')
print(cells.drop_duplicates('patient').condition.value_counts().to_string())


def abundance(df):
    """Within-compartment state fractions per patient, with the coordinated_programmes filters."""
    cnt = df.groupby(['patient', 'group', 'state']).size().rename('n').reset_index()
    tot = df.groupby(['patient', 'group']).size().rename('tot').reset_index()
    cnt = cnt.merge(tot, on=['patient', 'group'])
    cnt['frac'] = cnt.n / cnt.tot
    cnt = cnt[cnt.tot >= 50]
    AB = cnt.pivot_table(index='patient', columns='state', values='frac')
    return AB[AB.columns[AB.notna().sum() >= 10]]


def resid_on_dataset(v, ds):
    """Rank residuals of v after removing dataset means: the Spearman partial given dataset."""
    r = pd.Series(stats.rankdata(v), index=v.index)
    D = pd.get_dummies(ds.reindex(v.index), drop_first=True).astype(float)
    if D.shape[1] == 0:
        return r - r.mean()
    X = np.column_stack([np.ones(len(r)), D.values])
    beta, *_ = np.linalg.lstsq(X, r.values, rcond=None)
    return pd.Series(r.values - X @ beta, index=r.index)


def pairs_table(AB, ds=None, label=''):
    gm = {s: GROUP[NMAP[s]] for s in AB.columns}
    out = []
    for a in AB.columns:
        for b in AB.columns:
            if a >= b or gm[a] == gm[b]:
                continue
            d = AB[[a, b]].dropna()
            if len(d) < 10:
                continue
            if ds is None:
                r = stats.spearmanr(d[a], d[b])
                rho, p = float(r[0]), float(r[1])
            else:
                ra = resid_on_dataset(d[a], ds)
                rb = resid_on_dataset(d[b], ds)
                k = pd.get_dummies(ds.reindex(d.index), drop_first=True).shape[1]
                dof = len(d) - 2 - k
                if dof < 3:
                    continue
                rho = float(np.corrcoef(ra, rb)[0, 1])
                tstat = rho * np.sqrt(dof / max(1e-12, 1 - rho ** 2))
                p = float(2 * stats.t.sf(abs(tstat), dof))
            out.append(dict(analysis=label,
                            state_a=ann.label.get(a, a), group_a=gm[a],
                            state_b=ann.label.get(b, b), group_b=gm[b],
                            n_patients=len(d), rho=rho, p=p))
    P = pd.DataFrame(out)
    if len(P):
        P['FDR'] = fdr(P.p)
    return P


ptc = cells[cells.condition == 'PTC']
ds_all = cells.drop_duplicates('patient').set_index('patient').dataset
ds_ptc = ptc.drop_duplicates('patient').set_index('patient').dataset

AB_all, AB_ptc = abundance(cells), abundance(ptc)
print(f'\nall untreated primary : {AB_all.shape[0]} patients, {AB_all.shape[1]} states, '
      f'{ds_all.reindex(AB_all.index).nunique()} datasets')
print(f'untreated primary PTC : {AB_ptc.shape[0]} patients, {AB_ptc.shape[1]} states, '
      f'{ds_ptc.reindex(AB_ptc.index).nunique()} datasets')

ANALYSES = [
    ('all untreated primary (as published)', AB_all, None),
    ('untreated primary PTC only', AB_ptc, None),
    ('untreated primary PTC, dataset partialled out', AB_ptc, ds_ptc),
]
allP, summ = [], []
for label, AB, ds in ANALYSES:
    P = pairs_table(AB, ds, label)
    if not len(P):
        continue
    allP.append(P)
    summ.append(dict(analysis=label, n_patients=AB.shape[0], n_states=AB.shape[1],
                     n_pairs=len(P), n_FDR05=int((P.FDR < 0.05).sum()),
                     pct_FDR05=float(100 * (P.FDR < 0.05).mean()),
                     median_abs_rho=float(P.rho.abs().median()),
                     median_rho=float(P.rho.median())))
PR = pd.concat(allP, ignore_index=True)
PR.to_csv(f'{OUT}/table_cross_compartment_pairs_sensitivity.tsv', sep='\t', index=False)
S = pd.DataFrame(summ)
S.to_csv(f'{OUT}/table_coordination_summary.tsv', sep='\t', index=False)
print('\n=== cross-compartment coordination under each restriction ===')
print(S.round(3).to_string(index=False))

# do the pairs that were significant in the published analysis hold up?
base = PR[PR.analysis == 'all untreated primary (as published)'].copy()
base['key'] = base.state_a + ' | ' + base.state_b
sig_base = set(base.loc[base.FDR < 0.05, 'key'])
hold = []
for label in [a[0] for a in ANALYSES[1:]]:
    sub = PR[PR.analysis == label].copy()
    sub['key'] = sub.state_a + ' | ' + sub.state_b
    sub = sub[sub.key.isin(sig_base)]
    merged = sub.merge(base[['key', 'rho']], on='key', suffixes=('', '_published'))
    hold.append(dict(analysis=label, n_published_significant_pairs_testable=len(sub),
                     n_still_FDR05=int((sub.FDR < 0.05).sum()),
                     pct_still_FDR05=float(100 * (sub.FDR < 0.05).mean()) if len(sub) else np.nan,
                     pct_same_sign=float(100 * (np.sign(merged.rho) ==
                                                np.sign(merged.rho_published)).mean()),
                     spearman_rho_vs_published=float(stats.spearmanr(
                         merged.rho, merged.rho_published)[0]) if len(merged) > 4 else np.nan))
H = pd.DataFrame(hold)
H.to_csv(f'{OUT}/table_published_pairs_retention.tsv', sep='\t', index=False)
print('\n=== do the published significant pairs hold up? ===')
print(H.round(3).to_string(index=False))

json.dump(dict(seed=SEED, summary=S.round(4).to_dict('records'),
               retention=H.round(4).to_dict('records'),
               n_ptc_patients=int(AB_ptc.shape[0]), n_all_patients=int(AB_all.shape[0])),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print(f'\nwritten to {OUT}')
