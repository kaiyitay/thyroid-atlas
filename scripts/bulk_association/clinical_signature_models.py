"""Signature benchmarking: single-cell-derived signatures against clinical features for N1.

Training: TCGA-THCA primary tumours with pN0 / pN1 (NX excluded); 5x5-fold CV and leave-site-out CV
(hospitals held out together). External validation: GSE60542 (primary PTC, N0 vs N1, Affymetrix GPL570;
note N0/N1 in this cohort are matched for stage/ETE, so it tests signal beyond stage).

Models (all penalised logistic regression; hyper-parameters tuned inside the training folds):
  M1  clinical             age, sex, histology (classical vs other), pT3-4, ETE
  M2  bulk RNA             genome-wide expression (top-variance genes chosen inside each fold)
  M3  clinical + scSig     M1 + scores of all single-cell programmes from the atlas (malignant thyrocyte
                           substates, fibroblast/myeloid/endothelial subclusters, lymphoid compartments)
  M4  clinical + bulk RNA  (supplementary: is the gain from single-cell priors or from any RNA?)

Gene-level inputs are z-scored within each cohort so models transfer between RNA-seq and arrays.
"""
import os, sys, json, warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.base import BaseEstimator, TransformerMixin
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW = f'{ROOT}/data/raw'
PROGRAMMES = OUT = f'{ROOT}/results/v3_invasion/bulk_cohorts'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)

from utils.bulk_cohorts import load_bulk_cohorts

C = load_bulk_cohorts(write_cohort_table=True, verbose=True)
tpm, samp, clin, expr_t, y_t, X_clin_t = C.tpm, C.samp, C.clin, C.expr_t, C.y_t, C.X_clin_t
arr, ch, prim, expr_v, y_v, X_clin_v = C.arr, C.ch, C.prim, C.expr_v, C.y_v, C.X_clin_v

# ------------------------------------------------------------------ single-cell-derived features
# ALL outcome-agnostic programmes from the atlas (malignant substates, TME subclusters, lymphoid compartments).
# No programme is selected using N stage, so TCGA cross-validation is not contaminated.
common = expr_t.columns.intersection(expr_v.columns)


def zscore(df):
    return (df - df.mean()) / df.std(ddof=0).replace(0, 1)


Zt, Zv = zscore(expr_t[common]), zscore(expr_v[common])
sig_sets = json.load(open(f'{PROGRAMMES}/sc_programmes.json'))
sig_sets = {k: [x for x in v if x in common] for k, v in sig_sets.items()}
sig_sets = {k: v for k, v in sig_sets.items() if len(v) >= 5}
json.dump(sig_sets, open(f'{OUT}/signature_gene_sets.json', 'w'), indent=1)


def scores(Z):
    return pd.DataFrame({k: Z[v].mean(1) for k, v in sig_sets.items()})


S_t, S_v = scores(Zt), scores(Zv)
sc_cols = list(S_t.columns)
print('single-cell features:', len(sc_cols), {k: len(v) for k, v in sig_sets.items()})


class TopVar(BaseEstimator, TransformerMixin):
    def __init__(self, k=500): self.k = k
    def fit(self, X, y=None):
        self.idx_ = np.argsort(np.asarray(X).var(0))[::-1][:self.k]; return self
    def transform(self, X): return np.asarray(X)[:, self.idx_]


class SelectCols(BaseEstimator, TransformerMixin):
    def __init__(self, cols=None, rna=None): self.cols, self.rna = cols, rna
    def fit(self, X, y=None):
        if self.rna:
            Xr = X[:, self.cols[1]]
            self.idx_ = self.cols[1][np.argsort(Xr.var(0))[::-1][:self.rna]]
        return self
    def transform(self, X):
        return X[:, list(self.cols[0]) + (list(self.idx_) if self.rna else [])]


def logit(C_grid=(0.01, 0.03, 0.1, 0.3, 1), l1=(0.0, 0.5)):
    return LogisticRegression(penalty='elasticnet', solver='saga', max_iter=5000, class_weight='balanced'), \
        {'clf__C': list(C_grid), 'clf__l1_ratio': list(l1)}


clin_cols = list(X_clin_t.columns)
Xt_all = pd.concat([X_clin_t, S_t, Zt], axis=1)
Xv_all = pd.concat([X_clin_v, S_v, Zv], axis=1)
ci = lambda cols: np.array([Xt_all.columns.get_loc(c) for c in cols])
gene_idx = ci(list(common))
models = {
    'M1 Clinical': dict(cols=(ci(clin_cols), None), rna=None),
    'M2 Bulk RNA (genome-wide)': dict(cols=(np.array([], int), gene_idx), rna=1000),
    'M3 Clinical + single-cell signatures': dict(cols=(ci(clin_cols + sc_cols), None), rna=None),
    'M4 Clinical + bulk RNA (supplementary)': dict(cols=(ci(clin_cols), gene_idx), rna=1000),
}


def make_pipe(spec):
    clf, grid = logit()
    return GridSearchCV(Pipeline([('sel', SelectCols(spec['cols'], spec['rna'])), ('sc', StandardScaler()), ('clf', clf)]),
                        grid, cv=StratifiedKFold(5, shuffle=True, random_state=1), scoring='roc_auc', n_jobs=10)


Xt_np, yt_np = Xt_all.values.astype(float), y_t.values
sites = y_t.index.str.split('-').str[1].values   # TCGA tissue-source-site code
print('TCGA tissue-source sites:', len(set(sites)))
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
rows, oof = [], {}
for name, spec in models.items():
    preds = np.zeros((5, len(yt_np)))
    aucs, aps = [], []
    for i, (tr, te) in enumerate(cv.split(Xt_np, yt_np)):
        m = make_pipe(spec).fit(Xt_np[tr], yt_np[tr])
        p = m.predict_proba(Xt_np[te])[:, 1]
        preds[i // 5, te] = p
        aucs.append(roc_auc_score(yt_np[te], p)); aps.append(average_precision_score(yt_np[te], p))
    oof[name] = preds.mean(0)
    # leave-site-out: TCGA tissue-source sites (hospitals) held out together, 5 groups
    site_pred = np.zeros(len(yt_np))
    for tr, te in GroupKFold(n_splits=5).split(Xt_np, yt_np, groups=sites):
        site_pred[te] = make_pipe(spec).fit(Xt_np[tr], yt_np[tr]).predict_proba(Xt_np[te])[:, 1]
    oof[name + '__site'] = site_pred
    final = make_pipe(spec).fit(Xt_np, yt_np)
    pv = final.predict_proba(Xv_all[Xt_all.columns].values.astype(float))[:, 1]
    bs = []
    for _ in range(2000):
        b = rng.integers(0, len(y_v), len(y_v))
        if y_v.values[b].min() != y_v.values[b].max(): bs.append(roc_auc_score(y_v.values[b], pv[b]))
    rows.append(dict(model=name, n_features=('genome-wide' if spec['rna'] and not len(spec['cols'][0]) else len(spec['cols'][0]) + (spec['rna'] or 0)),
                     TCGA_cv_AUROC=np.mean(aucs), TCGA_cv_AUROC_sd=np.std(aucs), TCGA_cv_AUPRC=np.mean(aps),
                     TCGA_cv_AUPRC_sd=np.std(aps), TCGA_leave_site_out_AUROC=roc_auc_score(yt_np, site_pred),
                     TCGA_leave_site_out_AUPRC=average_precision_score(yt_np, site_pred), GSE60542_AUROC=roc_auc_score(y_v, pv),
                     GSE60542_AUROC_lo=np.percentile(bs, 2.5), GSE60542_AUROC_hi=np.percentile(bs, 97.5),
                     GSE60542_AUPRC=average_precision_score(y_v, pv)))
    oof[name + '__ext'] = pv
    if name.startswith('M3') or name.startswith('M1'):
        est = final.best_estimator_
        cols = Xt_all.columns[spec['cols'][0]]
        coef = pd.Series(est.named_steps['clf'].coef_.ravel(), index=cols)
        coef.sort_values().to_csv(f'{OUT}/coefficients_{name.split()[0]}.tsv', sep='\t', header=['std_coef'])
        base = roc_auc_score(yt_np, final.predict_proba(Xt_np)[:, 1])
        imp = {}
        for j, cname in zip(spec['cols'][0], cols):   # permute only the columns this model uses
            drops = []
            for r in range(20):
                Xp = Xt_np.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
                drops.append(base - roc_auc_score(yt_np, final.predict_proba(Xp)[:, 1]))
            imp[cname] = np.mean(drops)
        pd.Series(imp, name='perm_importance').rename_axis('feature').sort_values(ascending=False)\
            .to_csv(f'{OUT}/perm_importance_{name.split()[0]}.tsv', sep='\t')
    print(rows[-1], flush=True)

res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/table2_model_performance.tsv', sep='\t', index=False)


# paired bootstrap of the M3 - M1 difference (TCGA out-of-fold, and external)
def paired_delta(y, a, b, n=2000):
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d); return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), np.mean(d <= 0)


k1, k2, k3, k4 = list(models)   # order: M1, M2, M3, M4
assert k3.startswith('M3') and k2.startswith('M2')
pd.DataFrame({k: v for k, v in oof.items() if not k.endswith('__ext')}, index=y_t.index).to_csv(f'{OUT}/oof_predictions_tcga.tsv', sep='\t')
pd.DataFrame({k: v for k, v in oof.items() if k.endswith('__ext')}, index=y_v.index).to_csv(f'{OUT}/predictions_gse60542.tsv', sep='\t')
delta = pd.DataFrame([
    dict(comparison='M3 vs M1', cohort='TCGA (out-of-fold)', **dict(zip(['dAUC', 'lo', 'hi', 'p_one_sided'], paired_delta(yt_np, oof[k3], oof[k1])))),
    dict(comparison='M3 vs M1', cohort='GSE60542 (external)', **dict(zip(['dAUC', 'lo', 'hi', 'p_one_sided'], paired_delta(y_v.values, oof[k3 + '__ext'], oof[k1 + '__ext'])))),
    dict(comparison='M3 vs M2', cohort='TCGA (out-of-fold)', **dict(zip(['dAUC', 'lo', 'hi', 'p_one_sided'], paired_delta(yt_np, oof[k3], oof[k2])))),
    dict(comparison='M3 vs M2', cohort='GSE60542 (external)', **dict(zip(['dAUC', 'lo', 'hi', 'p_one_sided'], paired_delta(y_v.values, oof[k3 + '__ext'], oof[k2 + '__ext'])))),
])
delta.to_csv(f'{OUT}/model_comparison_bootstrap.tsv', sep='\t', index=False)
print(res.to_string()); print(delta.to_string())

# univariable association of single-cell scores with N stage (both cohorts)
from scipy.stats import mannwhitneyu
uni = []
for c in sc_cols:
    for coh, S, y in [('TCGA', S_t, y_t), ('GSE60542', S_v, y_v)]:
        a, b = S.loc[y.index[y == 1], c], S.loc[y.index[y == 0], c]
        uni.append(dict(feature=c, cohort=coh, AUROC=roc_auc_score(y, S.loc[y.index, c]), p=mannwhitneyu(a, b).pvalue))
uni = pd.DataFrame(uni); uni.to_csv(f'{OUT}/univariable_sc_scores.tsv', sep='\t', index=False)

# ------------------------------------------------------------------ figures
cols = {'M1': '#7f8c8d', 'M2': '#2874a6', 'M3': '#c0392b', 'M4': '#d4ac0d'}
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for name in models:
    c = cols[name[:2]]
    f, t, _ = roc_curve(yt_np, oof[name]); axes[0].plot(f, t, c=c, lw=2 if name[:2] != 'M4' else 1, ls='-' if name[:2] != 'M4' else '--',
                                                       label=f"{name} (AUC {res.set_index('model').loc[name, 'TCGA_cv_AUROC']:.2f})")
    pr, rc, _ = precision_recall_curve(yt_np, oof[name]); axes[1].plot(rc, pr, c=c, lw=2 if name[:2] != 'M4' else 1, ls='-' if name[:2] != 'M4' else '--')
    f, t, _ = roc_curve(y_v, oof[name + '__ext']); axes[2].plot(f, t, c=c, lw=2 if name[:2] != 'M4' else 1, ls='-' if name[:2] != 'M4' else '--',
                                                                label=f"{name.split(' ')[0]} (AUC {res.set_index('model').loc[name, 'GSE60542_AUROC']:.2f})")
for ax in (axes[0], axes[2]): ax.plot([0, 1], [0, 1], 'k:', lw=.8); ax.set_xlabel('1 - specificity'); ax.set_ylabel('Sensitivity')
axes[1].axhline(yt_np.mean(), c='k', ls=':', lw=.8); axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
axes[0].set_title(f'TCGA-THCA, 5x5-fold CV (N1={yt_np.sum()}, N0={(1 - yt_np).sum()})'); axes[0].legend(fontsize=7, loc='lower right')
axes[1].set_title('TCGA-THCA precision-recall'); axes[2].set_title(f'External: GSE60542 (N1={y_v.sum()}, N0={(1 - y_v).sum()})')
axes[2].legend(fontsize=7, loc='lower right')
plt.tight_layout(); plt.savefig(f'{OUT}/fig2a_roc_pr.png', dpi=200); plt.close()

pi3 = pd.read_csv(f'{OUT}/perm_importance_M3.tsv', sep='\t', index_col=0).head(12)[::-1]
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.barh(pi3.index, pi3.perm_importance, color=['#c0392b' if i not in clin_cols else '#7f8c8d' for i in pi3.index])
ax.set_xlabel('Permutation importance (drop in AUROC)'); ax.set_title('M3: most important predictors\n(red = single-cell-derived, grey = clinical)')
plt.tight_layout(); plt.savefig(f'{OUT}/fig2b_importance.png', dpi=200); plt.close()
