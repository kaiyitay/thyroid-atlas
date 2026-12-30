"""Association of atlas states and cell-restricted pathways with invasion in bulk tumour tissue.

Biology-first association (no predictor is built).

Signatures  108 robust/provisional v3 states (top-25 markers) + 20 cell-restricted pathways
            (results/v3_fna/inputs). Score = mean of within-cohort z-scored genes.
Cohorts
  TCGA-THCA  primary PTC RNA-seq. Endpoints: N1 vs N0, any ETE, gross ETE (pT4).
             Model per signature: logistic(endpoint ~ score_SD + ABSOLUTE purity + age + sex
             + BRAF V600E + non-classical histology). Unadjusted AUROC also reported.
             BH FDR across signatures, per endpoint.
  GSE60542   primary PTC Affymetrix (n~28; N0/N1 matched for stage/ETE by design, so it tests
             signal beyond stage). Endpoints: N1, ETE, vascular invasion. Mann-Whitney AUROC.
             Plus LN metastasis vs paired primary (Wilcoxon), with an epithelial-content
             adjustment; immune states in LN are confounded by the node itself.
Output      results/v3_invasion/  (tables + figure), merged with the FNA readout class.
"""
import os, sys, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW, INP, OUT = f'{ROOT}/data/raw', f'{ROOT}/results/v3_fna/inputs', f'{ROOT}/results/v3_invasion'
os.makedirs(OUT, exist_ok=True)

from utils.discovery_inputs import load_discovery_inputs, tcga_state_associations, score, zscore

D = load_discovery_inputs(write_scores=True, verbose=True)
SIG, KIND, CMP, RNAME, LIN, EPI, ret = D.SIG, D.KIND, D.CMP, D.RNAME, D.LIN, D.EPI, D.ret
tpm, samp, ch60, prim60, arr60 = D.tpm, D.samp, D.ch60, D.prim60, D.arr60
cl, Et, COV, ENDP_T, braf, ras = D.cl, D.Et, D.COV, D.ENDP_T, D.braf, D.ras
S_t, NG_t, LS_t, lin_of = D.S_t, D.NG_t, D.LS_t, D.lin_of
z = zscore

T = tcga_state_associations(D)

# ---------------------------------------------------------------- GSE60542 primaries
E60 = arr60[prim60.index].T
S60 = pd.DataFrame({k: score(E60, v)[0] for k, v in SIG.items()})
ENDP_V = {'N1': (prim60['n0'] == 'N1').astype(float),
          'ETE': (prim60['extrathyroidal.extension..where'] == 'yes').astype(float),
          'Vascular invasion': prim60['vascular.invasion'].map({'yes': 1.0, 'no': 0.0})}
vrows = []
for ep, y in ENDP_V.items():
    y = y.dropna()
    if y.nunique() < 2: continue
    for k in SIG:
        s = S60.loc[y.index, k]
        vrows.append(dict(signature=k, cohort='GSE60542', endpoint=ep, n=len(y), n_pos=int(y.sum()),
                          AUROC=roc_auc_score(y, s), p=stats.mannwhitneyu(s[y == 1], s[y == 0]).pvalue))
V = pd.DataFrame(vrows)
print('GSE60542:', {k: v.dropna().value_counts().to_dict() for k, v in ENDP_V.items()})

# LN metastasis vs paired primary
ch2 = ch60.copy(); ch2['tissue'] = ch2.title.str.split(',').str[1].str.strip()
ch2['pid'] = ch2.title.str.split(',').str[0].str.extract(r'^(\d+)')[0]
ch2['rep'] = ch2.title.str.split(',').str[0].str.contains(r'\d+[a-z]-')
ln = ch2[(ch2.tissue == 'Lymph node metastasis') & ~ch2.rep].drop_duplicates('pid')
pairs = ch2.loc[prim60.index].reset_index().merge(ln.reset_index()[['index', 'pid']].rename(columns={'index': 'ln'}), on='pid')
Ep = arr60[list(pairs['index']) + list(pairs.ln)].T
epi = score(Ep, EPI)[0]
prow = []
for k, v in SIG.items():
    s = score(Ep, v)[0]
    res = s - sm.OLS(s, sm.add_constant(epi)).fit().fittedvalues
    d = s.loc[pairs.ln].values - s.loc[pairs['index']].values
    da = res.loc[pairs.ln].values - res.loc[pairs['index']].values
    prow.append(dict(signature=k, n_pairs=len(d), LN_minus_primary_SD=d.mean() / s.std(), n_up=int((d > 0).sum()),
                     p=stats.wilcoxon(d).pvalue, LN_minus_primary_SD_epiadj=da.mean() / s.std(),
                     n_up_epiadj=int((da > 0).sum()), p_epiadj=stats.wilcoxon(da).pvalue))
P = pd.DataFrame(prow).set_index('signature')
print('LN-primary pairs:', len(pairs))

# ---------------------------------------------------------------- combine
W = T.pivot(index='signature', columns='endpoint', values=['OR_adj', 'p_adj', 'FDR_adj', 'OR_comp', 'FDR_comp', 'AUROC', 'OR_unadj', 'FDR_unadj'])
W.columns = [f'{a}|{b}' for a, b in W.columns]
Vw = V.pivot(index='signature', columns='endpoint', values=['AUROC', 'p']); Vw.columns = [f'GSE60542_{a}|{b}' for a, b in Vw.columns]
S = pd.DataFrame({'kind': pd.Series(KIND), 'compartment': pd.Series(CMP), 'n_genes_TCGA': pd.Series(NG_t)}).join(W).join(Vw)
S = S.join(P.add_prefix('LNpair_'))
S['FNA_readout'] = ret.FNA_readout.reindex([RNAME.get(k, k) for k in S.index]).values


def call(r):
    sig = [ep for ep in ENDP_T if r[f'FDR_adj|{ep}'] < 0.05]
    if not sig: return 'no association'
    dirs = {np.sign(np.log(r[f'OR_adj|{ep}'])) for ep in sig}
    return ('higher in invasive' if dirs == {1} else 'lower in invasive' if dirs == {-1} else 'mixed') + f' ({", ".join(sig)})'


S['TCGA_call'] = S.apply(call, axis=1)
def spec(r):
    sig = [ep for ep in ('N1', 'ETE') if r[f'FDR_comp|{ep}'] < 0.05]
    if not sig: return ''
    return ('up' if r[f'OR_comp|{sig[0]}'] > 1 else 'down') + ' beyond compartment (' + ', '.join(sig) + ')'
S['state_specific'] = S.apply(spec, axis=1)
# GSE60542 support: same direction as TCGA N1/ETE with AUROC distance >= 0.1
def support(r):
    out = []
    for ep in ('N1', 'ETE'):
        if r[f'FDR_adj|{ep}'] < 0.05 and pd.notna(r.get(f'GSE60542_AUROC|{ep}')):
            up = r[f'OR_adj|{ep}'] > 1; a = r[f'GSE60542_AUROC|{ep}']
            out.append(f'{ep}:' + ('agrees' if (a >= 0.6 if up else a <= 0.4) else 'no'))
    return ';'.join(out)
S['GSE60542_support'] = S.apply(support, axis=1)
S = S.sort_values('p_adj|N1')
S.to_csv(f'{OUT}/table_invasion_association.tsv', sep='\t')
T.to_csv(f'{OUT}/table_tcga_long.tsv', sep='\t', index=False)
V.to_csv(f'{OUT}/table_gse60542_long.tsv', sep='\t', index=False)

# ---------------------------------------------------------------- summary prints
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60); pd.set_option('display.max_rows', 200)
print('\nTCGA calls by kind:\n', pd.crosstab(S.TCGA_call.str.split(' \\(').str[0], S.kind))
cols = ['compartment', 'OR_adj|N1', 'FDR_adj|N1', 'OR_adj|ETE', 'FDR_adj|ETE', 'OR_comp|N1', 'FDR_comp|N1', 'OR_comp|ETE', 'FDR_comp|ETE',
        'GSE60542_AUROC|N1', 'GSE60542_AUROC|ETE', 'LNpair_LN_minus_primary_SD_epiadj', 'LNpair_n_up_epiadj', 'FNA_readout']
hit = S[S.TCGA_call != 'no association']
print(f'\n{len(hit)} signatures associated (FDR<0.05 adjusted, any endpoint):')
print(hit[cols].round(3).to_string())
print('\nInvasion-associated x FNA readout:\n', pd.crosstab(hit.FNA_readout.fillna('n/a'), hit.TCGA_call.str.split(' \\(').str[0]).to_string())
sp = S[S.state_specific != '']
print(f'\n{len(sp)} state-specific (beyond compartment amount):')
print(sp[['compartment', 'state_specific', 'OR_comp|N1', 'FDR_comp|N1', 'OR_comp|ETE', 'FDR_comp|ETE', 'GSE60542_AUROC|N1', 'GSE60542_AUROC|ETE', 'LNpair_n_up_epiadj', 'LNpair_p_epiadj', 'FNA_readout']].round(3).to_string())

# ---------------------------------------------------------------- figure: forest for N1 and ETE
top = S[S.TCGA_call != 'no association'].copy()
top['m'] = top[['FDR_adj|N1', 'FDR_adj|ETE']].min(1)
top = top.sort_values('OR_adj|N1')
if len(top) > 40: top = top.loc[top.m.sort_values().index[:40]].sort_values('OR_adj|N1')
COL = {'retained, lesion/tissue-derived': '#2a9d8f', 'lost in FNA': '#e76f51', 'coherent but blood-confounded': '#e9c46a',
       'coherent only along technical background axis': '#8d99ae', 'not coordinated in tissue': '#bbbbbb'}
fig, axes = plt.subplots(1, 2, figsize=(13, 0.32 * len(top) + 1.8), sharey=True)
Tl = T.set_index(['signature', 'endpoint'])
for ax, ep in zip(axes, ('N1', 'ETE')):
    for i, k in enumerate(top.index):
        r = Tl.loc[(k, ep)]
        c = COL.get(top.loc[k, 'FNA_readout'], '#444444')
        ax.plot([r.lo_adj, r.hi_adj], [i, i], color=c, lw=1.5)
        ax.scatter(r.OR_adj, i, color=c, s=28, edgecolor='k' if r.FDR_adj < 0.05 else 'none', zorder=3)
    ax.axvline(1, color='k', lw=0.6); ax.set_xscale('log'); ax.set_title(f'TCGA {ep} (adjusted OR per SD)')
axes[0].set_yticks(range(len(top))); axes[0].set_yticklabels(top.index, fontsize=7)
for lab, c in COL.items(): axes[1].scatter([], [], color=c, label=lab)
axes[1].legend(fontsize=7, loc='lower right', title='FNA readout', title_fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/fig5_invasion_forest.png', dpi=200); plt.close()
print('done ->', OUT)

# ---------------------------------------------------------------- sensitivity: N1 beyond local stage and hospital
# GSE60542 matches N0/N1 for stage/ETE; mimic that in TCGA by adding pT3-4, ETE and tissue-source-site.
pT = cl.AJCC_TUMOR_PATHOLOGIC_PT.fillna('')
site = cl.TISSUE_SOURCE_SITE.where(cl.TISSUE_SOURCE_SITE.map(cl.TISSUE_SOURCE_SITE.value_counts()) >= 15, 'other')
X_extra = pd.concat([COV, pd.DataFrame({'pT3_4': pT.str.match(r'T[34]').astype(float).where(pT != ''),
                                        'ETEcov': ENDP_T['ETE']}, index=cl.index),
                     pd.get_dummies(site, prefix='site', drop_first=True).astype(float)], axis=1)
srow = []
for k in SIG:
    s = S_t[k]
    d = pd.concat([ENDP_T['N1'].rename('y'), (s / s.std()).rename('score'), X_extra], axis=1).dropna()
    try:
        f = sm.Logit(d.y, sm.add_constant(d.drop(columns='y'))).fit(disp=0, maxiter=200)
        srow.append(dict(signature=k, n=len(d), OR_N1_stage_site=np.exp(f.params['score']), p_N1_stage_site=f.pvalues['score']))
    except Exception as e:
        srow.append(dict(signature=k, n=len(d)))
SR = pd.DataFrame(srow).set_index('signature')
SR['FDR_N1_stage_site'] = multipletests(SR.p_N1_stage_site.fillna(1), method='fdr_bh')[1]
S = S.join(SR[['OR_N1_stage_site', 'FDR_N1_stage_site']])
S.to_csv(f'{OUT}/table_invasion_association.tsv', sep='\t')
k = S[S.FDR_N1_stage_site < 0.05].sort_values('OR_N1_stage_site')
print(f'\nN1 beyond stage/ETE/site (n={SR.n.max()}): {len(k)} signatures FDR<0.05')
print(k[['compartment', 'OR_N1_stage_site', 'FDR_N1_stage_site', 'OR_adj|N1', 'GSE60542_AUROC|N1', 'FNA_readout']].round(3).to_string())
