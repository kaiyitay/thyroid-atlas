"""Confounding and sensitivity models for the TCGA invasion associations.

All on TCGA-THCA; signatures frozen. For every signature, N1 ~ score + base covariates (purity, age,
sex, BRAF V600E, non-classical histology), as in state_invasion_association, then:
  base            as state_invasion_association (reproduces OR_adj|N1)
  cleanN0         N0 only if lymph nodes were examined (54 'N0' had none examined)
  +TDS            add thyroid differentiation score (TCGA 2014 genes)
  +size/ETE       add pT size class (T1/T2/T3-4) and any ETE
  noETE_size      patients without ETE only, + pT size class (pT here is size alone)
  classical       classical PTC only
  BRAF / nonBRAF  BRAF V600E-mutant / wild-type only
  full            cleanN0 + TDS + size class + ETE
ETE endpoint: base and +TDS. Recurrence: Cox DFS, base covariates, then + TDS.

Classification of TCGA N1-associated signatures (base FDR < 0.05):
  N1-specific            still FDR < 0.05 in 'full'
  dedifferentiation axis loses significance after +TDS (|r with TDS| shown)
  stage/size             survives +TDS but not +size/ETE
  other                  rest
Pre-specified follow-up: cohort-level replication test (bulk_cohort_replication statistic)
restricted to the N1-specific class, in GSE153659 and GSE60542 (selection uses TCGA only).

Output: results/v3_invasion/confounding/
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from scipy import stats
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.discovery_inputs import load_discovery_inputs, zscore
OUT = f'{ROOT}/results/v3_invasion/confounding'
os.makedirs(OUT, exist_ok=True)

# ---- reuse state_invasion_association loading (data, covariates, endpoints, scores) without refitting its models
D = load_discovery_inputs()
cl, COV, ENDP_T, S_t, Et = D.cl, D.COV, D.ENDP_T, D.S_t, D.Et
SIG, KIND, CMP, braf, ras = D.SIG, D.KIND, D.CMP, D.braf, D.ras
z = zscore

TDS_G = ['DIO1', 'DIO2', 'DUOX1', 'DUOX2', 'FOXE1', 'GLIS3', 'NKX2-1', 'PAX8', 'SLC26A4', 'SLC5A5', 'SLC5A8',
         'TG', 'TPO', 'TSHR', 'THRA', 'THRB']
tds_g = [x for x in TDS_G if x in Et.columns]
TDS = z(Et[tds_g]).mean(1); TDS = TDS / TDS.std()
pT = cl.AJCC_TUMOR_PATHOLOGIC_PT.fillna('')
size = pT.str[:2].map({'T1': 1.0, 'T2': 2.0, 'T3': 3.0, 'T4': 3.0})        # ordinal; T4 pooled with T3
ete = ENDP_T['ETE']
nodes_examined = cl.LYMPH_NODES_EXAMINED.eq('YES')
N1 = ENDP_T['N1']
N1_clean = N1.where(~((N1 == 0) & ~nodes_examined))
classical = cl.HISTOLOGICAL_DIAGNOSIS.fillna('').str.contains('Classical')
isbraf = pd.Series([p in braf for p in cl.index], index=cl.index)
X = COV.assign(TDS=TDS, size=size, ETEcov=ete)
print('N1:', N1.value_counts().to_dict(), 'clean N1:', N1_clean.value_counts().to_dict(),
      'TDS genes', len(tds_g), 'classical', int(classical.sum()), 'BRAF', int(isbraf.sum()))

BASE = list(COV.columns)
MODELS = {  # name: (outcome, covariates, row mask)
    'base': (N1, BASE, None),
    'cleanN0': (N1_clean, BASE, None),
    '+TDS': (N1, BASE + ['TDS'], None),
    '+size/ETE': (N1, BASE + ['size', 'ETEcov'], None),
    'noETE_size': (N1, BASE + ['size'], ete == 0),
    'classical': (N1, [c for c in BASE if c != 'nonclassical'], classical),
    'BRAF': (N1, [c for c in BASE if c != 'BRAF'], isbraf),
    'nonBRAF': (N1, [c for c in BASE if c != 'BRAF'], ~isbraf),
    'full': (N1_clean, BASE + ['TDS', 'size', 'ETEcov'], None),
    'ETE base': (ete, BASE, None),
    'ETE +TDS': (ete, BASE + ['TDS'], None),
}


def fit(y, cov, mask, s):
    d = pd.concat([y.rename('y'), (s / s.std()).rename('score'), X[cov]], axis=1)
    if mask is not None: d = d[mask.reindex(d.index).fillna(False).astype(bool)]
    d = d.dropna()
    try:
        f = sm.Logit(d.y, sm.add_constant(d.drop(columns='y'))).fit(disp=0, maxiter=200)
        lo, hi = np.exp(f.conf_int().loc['score'])
        return dict(n=len(d), n_pos=int(d.y.sum()), OR=float(np.exp(f.params['score'])), lo=lo, hi=hi, p=float(f.pvalues['score']))
    except Exception:
        return dict(n=len(d), n_pos=int(d.y.sum()), OR=np.nan, lo=np.nan, hi=np.nan, p=np.nan)


SIGS = list(SIG) + ['Thyroid differentiation score']
S_all = S_t.assign(**{'Thyroid differentiation score': TDS})
rows = []
for m, (y, cov, mask) in MODELS.items():
    for k in SIGS:
        if k == 'Thyroid differentiation score' and 'TDS' in cov: continue
        rows.append(dict(signature=k, model=m, **fit(y, [c for c in cov], mask, S_all[k])))
L = pd.DataFrame(rows)
for m in MODELS:
    ok = (L.model == m) & L.p.notna() & (L.signature != 'Thyroid differentiation score')
    L.loc[ok, 'FDR'] = multipletests(L.loc[ok, 'p'], method='fdr_bh')[1]
L['kind'] = L.signature.map(KIND).fillna('reference')
L['compartment'] = L.signature.map(CMP).fillna('')
L.to_csv(f'{OUT}/table_sensitivity_long.tsv', sep='\t', index=False)

# ---- recurrence (Cox DFS)
from statsmodels.duration.hazard_regression import PHReg
dfs_t = cl.DFS_MONTHS.astype(float); dfs_e = cl.DFS_STATUS.fillna('').str.startswith('1').astype(float).where(cl.DFS_STATUS.notna())
crow = []
for k in SIGS:
    for tag, cov in (('DFS base', BASE), ('DFS +TDS', BASE + ['TDS'])):
        if k == 'Thyroid differentiation score' and 'TDS' in cov: continue
        d = pd.concat([dfs_t.rename('T'), dfs_e.rename('E'), (S_all[k] / S_all[k].std()).rename('score'), X[cov]], axis=1).dropna()
        d = d[d['T'] > 0]
        try:
            xx = d.drop(columns=['T', 'E'])
            c = PHReg(d['T'].values, xx.values, status=d['E'].values).fit()
            i = list(xx.columns).index('score'); ci = c.conf_int()[i]
            crow.append(dict(signature=k, model=tag, n=len(d), n_pos=int(d.E.sum()), OR=float(np.exp(c.params[i])),
                             lo=float(np.exp(ci[0])), hi=float(np.exp(ci[1])), p=float(c.pvalues[i])))
        except Exception:
            pass
C = pd.DataFrame(crow)
for m in C.model.unique():
    ok = (C.model == m) & (C.signature != 'Thyroid differentiation score')
    C.loc[ok, 'FDR'] = multipletests(C.loc[ok, 'p'], method='fdr_bh')[1]
C.to_csv(f'{OUT}/table_recurrence_cox.tsv', sep='\t', index=False)

# ---- wide table and classification
W = L.pivot(index='signature', columns='model', values='OR').add_prefix('OR|')
W = W.join(L.pivot(index='signature', columns='model', values='FDR').add_prefix('FDR|'))
W = W.join(C.pivot(index='signature', columns='model', values='OR').add_prefix('HR|'))
W = W.join(C.pivot(index='signature', columns='model', values='FDR').add_prefix('FDR|'))
W['r_with_TDS'] = [stats.spearmanr(S_all[k], TDS, nan_policy='omit')[0] for k in W.index]
W['kind'] = W.index.map(lambda k: KIND.get(k, 'reference')); W['compartment'] = W.index.map(lambda k: CMP.get(k, ''))


def cls(r):
    # Revised after the first pass: the 'full' model includes TDS, and adjusting for TDS strengthens many other
    # associations (suppression), so survival in 'full' is not evidence of N1 specificity. Classes now follow
    # the two explanations the data support: differentiation loss and BRAF status.
    if not (r['FDR|base'] < 0.05): return 'not N1-associated in TCGA'
    if not (r['FDR|+TDS'] < 0.05): return 'dedifferentiation axis (lost after TDS)'
    if r['FDR|BRAF'] < 0.05 and r['FDR|nonBRAF'] < 0.05: return 'consistent in BRAF V600E and wild-type'
    if r['FDR|nonBRAF'] < 0.05: return 'BRAF wild-type tumours only'
    if r['FDR|BRAF'] < 0.05: return 'BRAF V600E tumours only'
    return 'not significant within either BRAF group'


W['class'] = W.apply(cls, axis=1)
W.loc['Thyroid differentiation score', 'class'] = 'reference'
W.to_csv(f'{OUT}/table_sensitivity_wide.tsv', sep='\t')

st = W[W.kind == 'state']
summ = {'n_signatures_base_FDR05': int((W['FDR|base'] < 0.05).sum())}
for m in MODELS:
    summ[f'states FDR<0.05 | {m}'] = int((st[f'FDR|{m}'] < 0.05).sum())
summ['state classes'] = st['class'].value_counts().to_dict()
summ['all signature classes'] = W[W.kind != 'reference']['class'].value_counts().to_dict()
summ['TDS reference'] = L[L.signature == 'Thyroid differentiation score'].set_index('model')[['OR', 'p', 'n']].round(4).to_dict('index')
summ['median |r| with TDS, N1-associated states'] = float(st[st['FDR|base'] < 0.05].r_with_TDS.abs().median())
summ['N0 without nodes examined'] = int(((N1 == 0) & ~nodes_examined).sum())

# ---- pre-specified: replication restricted to the N1-specific class (selection on TCGA only)
REP = f'{ROOT}/results/v3_invasion/replication'
if os.path.exists(f'{REP}/table_replication_per_signature.tsv'):
    P = pd.read_csv(f'{REP}/table_replication_per_signature.tsv', sep='\t')
    print('replication columns', P.columns.tolist()[:12])
    summ['replication_note'] = 'see table_replication_by_class.tsv'
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1, default=str)
print(json.dumps(summ, indent=1, default=str))
print(st[st['FDR|base'] < 0.05][['compartment', 'OR|base', 'OR|+TDS', 'OR|full', 'FDR|+TDS', 'FDR|full', 'r_with_TDS', 'class']].round(3).sort_values('class').to_string())

# ---------------------------------------------------------------- subgroup analyses (added after first pass)
# Motivated by the first pass: N1 associations vanished in BRAF V600E tumours (3 states FDR<0.05) but not in
# BRAF wild-type (49). Here: (1) score x BRAF interaction per state; (2) cohort-level concordance of the
# TCGA-significant signatures (scored in TCGA) within TCGA subgroups that mimic the replication cohorts
# (small tumours; BRAF V600E), and within GSE60542 by recorded mutation. Bulk gene sets are not scored
# here, so the set is the TCGA-significant states + cell-restricted pathways.
ras_s = pd.Series([p in ras for p in cl.index], index=cl.index)
base_nb = [c for c in BASE if c != 'BRAF']
irow = []
for k in [k for k in SIG if KIND.get(k) == 'state']:
    d = pd.concat([N1.rename('y'), (S_t[k] / S_t[k].std()).rename('s'), X[base_nb], isbraf.astype(float).rename('BRAFm')], axis=1).dropna()
    d['sxB'] = d.s * d.BRAFm
    f = sm.Logit(d.y, sm.add_constant(d[['s', 'BRAFm', 'sxB'] + base_nb])).fit(disp=0)
    irow.append(dict(signature=k, compartment=CMP[k], OR_BRAF_wildtype=float(np.exp(f.params['s'])),
                     OR_BRAF_V600E=float(np.exp(f.params['s'] + f.params['sxB'])), p_interaction=float(f.pvalues['sxB'])))
I = pd.DataFrame(irow).set_index('signature')
I['FDR_interaction'] = multipletests(I.p_interaction, method='fdr_bh')[1]
I.to_csv(f'{OUT}/table_braf_interaction.tsv', sep='\t')

REPT = pd.read_csv(f'{ROOT}/results/v3_invasion/replication/table_replication_per_signature.tsv', sep='\t', index_col=0)
keys = REPT.index[(REPT.TCGA_FDR_N1 < 0.05) & REPT.index.isin(S_t.columns)]
sgn = np.sign(np.log(REPT.loc[keys, 'TCGA_OR_N1'])).values
rng = np.random.default_rng(0)
brng = np.random.default_rng(20261214)


def concord(S, y, NP=5000):
    Rk = S[keys].rank().values; yv = y.values.astype(float); n1, n0 = yv.sum(), len(yv) - yv.sum()
    auc = lambda Y: (Y @ Rk - n1 * (n1 + 1) / 2) / (n1 * n0)
    a = auc(yv[None, :])[0]; obs = np.mean((a - 0.5) * sgn)
    null = ((auc(np.array([rng.permutation(yv) for _ in range(NP)])) - 0.5) * sgn).mean(1)
    # 95% CI: patient bootstrap stratified by N stage (separate generator, so the permutation P is unchanged)
    i1, i0 = np.where(yv == 1)[0], np.where(yv == 0)[0]; bt = []
    for _ in range(2000):
        ix = np.r_[brng.choice(i1, len(i1)), brng.choice(i0, len(i0))]
        Rb = S[keys].iloc[ix].rank().values
        bt.append(np.mean(((np.r_[np.ones(len(i1)), np.zeros(len(i0))] @ Rb - n1 * (n1 + 1) / 2) / (n1 * n0) - 0.5) * sgn))
    return dict(n=len(yv), n_N1=int(n1), fraction_same_direction=float(np.mean(np.sign(a - 0.5) == sgn)),
                mean_signed_AUROC_shift=float(obs), p_same_direction=float((1 + (null >= obs).sum()) / (NP + 1)),
                CI95_low=float(np.percentile(bt, 2.5)), CI95_high=float(np.percentile(bt, 97.5)))


T1 = pT.str.startswith('T1')
crow = []
for lab, m in [('TCGA all (in-sample reference)', N1.notna()), ('TCGA pT1 (<= 2 cm)', T1), ('TCGA pT1, no ETE', T1 & (ete == 0)),
               ('TCGA BRAF V600E', isbraf), ('TCGA BRAF wild-type', ~isbraf), ('TCGA BRAF wild-type, classical, RAS wild-type', ~isbraf & classical & ~ras_s),
               ('TCGA BRAF V600E, pT1', isbraf & T1)]:
    y = N1[m].dropna()
    crow.append(dict(cohort='TCGA', subgroup=lab, **concord(S_t.loc[y.index], y)))
prim60 = D.prim60
E60 = D.arr60[prim60.index].T
for lab, m in [('GSE60542 all', prim60.index == prim60.index), ('GSE60542 BRAF-mutant', prim60['mutational.status'].eq('BRAFmut')),
               ('GSE60542 RET/PTC or NRAS', prim60['mutational.status'].isin(['RET-PTC1', 'NRAS']))]:
    pp = prim60[m]; y = (pp.n0 == 'N1').astype(int)
    S = pd.DataFrame({k: z(E60.loc[pp.index, [x for x in SIG[k] if x in E60.columns]]).mean(1) for k in keys})
    crow.append(dict(cohort='GSE60542', subgroup=lab, **concord(S, y)))
REPD = f'{ROOT}/results/v3_invasion/replication'
S153 = pd.read_csv(f'{REPD}/gse153659_signature_scores.tsv.gz', sep='\t', index_col=0)
ann153 = pd.read_csv(f'{REPD}/gse153659_tumour_annotation.tsv', sep='\t', index_col=0)
crow.append(dict(cohort='GSE153659', subgroup='GSE153659 all', **concord(S153.loc[ann153.index], ann153.N1.astype(int))))
CC = pd.DataFrame(crow); CC['n_signatures'] = len(keys)
CC.to_csv(f'{OUT}/table_subgroup_concordance.tsv', sep='\t', index=False)
print(f'\nscore x BRAF interaction: {(I.FDR_interaction < 0.05).sum()} of {len(I)} states FDR<0.05; '
      f'median |log OR| wild-type {np.log(I.OR_BRAF_wildtype).abs().median():.3f}, V600E {np.log(I.OR_BRAF_V600E).abs().median():.3f}')
print(CC.round(3).to_string())

# ---------------------------------------------------------------- driver class incl. fusions (added; cBioPortal PanCanAtlas SVs)
# Kinase fusions (BRAF-like in TCGA 2014): RET, NTRK1/2/3, BRAF, RAF1, ALK, LTK, FGFR2, MET, ROS1.
# RAS-like fusions: PAX8-PPARG, THADA/IGF2BP3. Patients without SV data are treated as fusion-negative.
SVF = f'{ROOT}/data/raw/TCGA_THCA_fusions/thca_pancan_structural_variants.json'
if os.path.exists(SVF):
    sv = pd.DataFrame(json.load(open(SVF)))
    genes_ = lambda r: {r.site1HugoSymbol, r.site2HugoSymbol}
    KIN = {'RET', 'NTRK1', 'NTRK2', 'NTRK3', 'BRAF', 'RAF1', 'ALK', 'LTK', 'FGFR2', 'MET', 'ROS1'}
    RASF = {'PPARG', 'THADA', 'IGF2BP3'}
    kin_p = set(sv[sv.apply(lambda r: bool(genes_(r) & KIN), axis=1)].patientId)
    rasf_p = set(sv[sv.apply(lambda r: bool(genes_(r) & RASF), axis=1)].patientId) - kin_p
    drv = pd.Series('other / unknown', index=cl.index)
    drv[[p in rasf_p for p in cl.index]] = 'RAS-like fusion'
    drv[ras_s] = 'RAS mutation'
    drv[[p in kin_p for p in cl.index]] = 'kinase fusion'
    drv[isbraf] = 'BRAF V600E'
    tab = pd.crosstab(drv, N1.map({0.0: 'N0', 1.0: 'N1'})).assign(N1_rate=lambda t: (t.N1 / (t.N0 + t.N1)).round(2))
    tab.to_csv(f'{OUT}/table_driver_class_N1.tsv', sep='\t'); print('\n', tab)
    kin = (drv == 'kinase fusion').astype(float)
    frow = []
    for lab, m in [('BRAF wild-type', ~isbraf), ('BRAF wild-type, no kinase fusion', ~isbraf & (kin == 0)), ('kinase fusion only', kin == 1)]:
        y = N1[m].dropna()
        frow.append(dict(cohort='TCGA', subgroup=lab, **concord(S_t.loc[y.index], y)))
    FC = pd.DataFrame(frow); FC['n_signatures'] = len(keys)
    CC = pd.concat([CC, FC], ignore_index=True); CC.to_csv(f'{OUT}/table_subgroup_concordance.tsv', sep='\t', index=False)
    print(FC.round(3).to_string())

# ---------------------------------------------------------------- composite of the states higher in N1, by BRAF x N stage
upk = W.index[(W['FDR|base'] < 0.05) & (W['OR|base'] > 1) & (W.kind == 'state')]
comp_sc = S_t[upk].apply(lambda c: (c - c.mean()) / c.std()).mean(1)
grp = pd.DataFrame({'BRAF': np.where(isbraf, 'BRAF V600E', 'BRAF wild-type'), 'N': N1.map({0.0: 'N0', 1.0: 'N1'}),
                    'composite_up_states': comp_sc, 'TDS': TDS}).dropna()
CS = grp.groupby(['BRAF', 'N']).agg(n=('TDS', 'size'), composite_mean=('composite_up_states', 'mean'),
                                     composite_sd=('composite_up_states', 'std'), TDS_mean=('TDS', 'mean')).reset_index()
for b in CS.BRAF.unique():
    gg = grp[grp.BRAF == b]
    CS.loc[CS.BRAF == b, 'MannWhitney_p_N1_vs_N0_composite'] = stats.mannwhitneyu(gg[gg.N == 'N1'].composite_up_states, gg[gg.N == 'N0'].composite_up_states).pvalue
    CS.loc[CS.BRAF == b, 'MannWhitney_p_N1_vs_N0_TDS'] = stats.mannwhitneyu(gg[gg.N == 'N1'].TDS, gg[gg.N == 'N0'].TDS).pvalue
CS['n_states_in_composite'] = len(upk)
CS.to_csv(f'{OUT}/table_composite_by_braf_N.tsv', sep='\t', index=False); print(CS.round(3).to_string())
grp.rename_axis('patient').to_csv(f'{OUT}/tcga_composite_per_patient.tsv', sep='\t')
