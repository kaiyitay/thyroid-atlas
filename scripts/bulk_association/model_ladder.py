"""Incremental discrimination of nodal status by successive layers of predictors.

Conventional and regularised logistic regression with cross-validation, AUROC, log loss and
calibration. No gradient boosting and no model zoo: the comparison is between information layers,
not between algorithms.

The ladder adds one layer at a time:
  1  clinical covariates alone
  2  + BRAF V600E mutation status
  3  + the molecular subtype score (published BRS)
  4  + the 103 state signatures
  5  + subtype score AND state signatures

Standardisation and the choice of regularisation strength are fitted on the training part of each
outer fold only, with an inner cross-validation. The outer loop is repeated stratified k-fold, so
every number carries a spread across repeats rather than one split's luck.

Output: results/v4_ladder/
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
import statsmodels.api as sm

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, FastScorer

OUT = f'{ROOT}/results/v4_ladder'
os.makedirs(OUT, exist_ok=True)
N_SPLITS, N_REPEATS = 5, int(os.environ.get('V4_N_REPEATS', '10'))
T = TCGA()
F = FastScorer(T.Et)

pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUB = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(T.Et.index)


def design(endpoint):
    pop = T.population(endpoint, SUB.rename('subtype'))
    y = T.nodal[endpoint].reindex(pop).astype(int)
    cov = T.COV.reindex(pop)
    # rung 1 is clinical only, so BRAF V600E is held back out of the covariate block and added at rung 2
    braf = cov['BRAF'].astype(float).rename('BRAF_V600E')
    clin = cov.drop(columns=['BRAF'])
    sub = SUB.reindex(pop).rename('subtype')
    sig = pd.DataFrame({k: F.score(F.cols(T.sigs[k])) for k in T.states},
                       index=F.index).reindex(pop)
    blocks = {
        '1. clinical': clin,
        '2. + BRAF V600E': pd.concat([clin, braf], axis=1),
        '3. + subtype score': pd.concat([clin, braf, sub], axis=1),
        '4. + state signatures': pd.concat([clin, braf, sig], axis=1),
        '5. + subtype and signatures': pd.concat([clin, braf, sub, sig], axis=1),
    }
    return y, blocks, pop


def model_for(X):
    """Plain logistic regression for a handful of predictors; ridge with an inner CV once the 103
    signatures are in, since 103 predictors on a few hundred patients cannot be fitted unpenalised."""
    if X.shape[1] <= 10:
        return Pipeline([('s', StandardScaler()),
                         ('m', LogisticRegression(max_iter=2000, C=1e6))])
    return Pipeline([('s', StandardScaler()),
                     ('m', LogisticRegressionCV(Cs=np.logspace(-3, 2, 12), cv=5, max_iter=4000,
                                                scoring='neg_log_loss', penalty='l2',
                                                random_state=SEED))])


def calibration(y, p):
    """Slope and intercept of the logit-linear recalibration; slope 1 and intercept 0 is perfect."""
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    try:
        r = sm.Logit(y, sm.add_constant(lp)).fit(disp=0)
        return float(r.params[1]), float(r.params[0])
    except Exception:
        return np.nan, np.nan


rows, preds, perrep = [], {}, {}
for endpoint in ['N1', 'N1_strict']:
    y, blocks, pop = design(endpoint)
    print(f'=== {endpoint}: n={len(y)}, N1={int(y.sum())} ===', flush=True)
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    folds = list(cv.split(np.zeros(len(y)), y.values))
    for name, X in blocks.items():
        Xv = X.astype(float).fillna(X.astype(float).median())
        oof = np.full((N_REPEATS, len(y)), np.nan)
        for i, (tr, te) in enumerate(folds):
            rep = i // N_SPLITS
            m = model_for(Xv)
            m.fit(Xv.iloc[tr], y.iloc[tr])
            oof[rep, te] = m.predict_proba(Xv.iloc[te])[:, 1]
        au = [roc_auc_score(y, oof[r]) for r in range(N_REPEATS)]
        ll = [log_loss(y, oof[r]) for r in range(N_REPEATS)]
        cal = [calibration(y.values, oof[r]) for r in range(N_REPEATS)]
        rows.append(dict(endpoint=endpoint, model=name, n_predictors=Xv.shape[1], n=len(y),
                         AUROC=float(np.mean(au)), AUROC_lo=float(np.percentile(au, 2.5)),
                         AUROC_hi=float(np.percentile(au, 97.5)),
                         log_loss=float(np.mean(ll)), log_loss_sd=float(np.std(ll)),
                         calibration_slope=float(np.nanmean([c[0] for c in cal])),
                         calibration_intercept=float(np.nanmean([c[1] for c in cal]))))
        preds[(endpoint, name)] = oof
        perrep[(endpoint, name)] = dict(auroc=au, log_loss=ll)
        print(f'  {name:32s} AUROC {np.mean(au):.3f}  log loss {np.mean(ll):.3f}', flush=True)
L = pd.DataFrame(rows)
L.to_csv(f'{OUT}/table_model_ladder.tsv', sep='\t', index=False)
print('\n=== the ladder ===')
print(L.round(4).to_string(index=False))

# ---------------------------------------------------------------- increments, with uncertainty
# Each increment is computed WITHIN a cross-validation repeat and then summarised across repeats, so it
# carries an interval. AUROC increments are reported as differences only: a ratio of two AUROC
# differences is not a ratio of information, because AUROC is a rank statistic with an arbitrary scale
# relative to likelihood. Log loss IS on a likelihood scale (mean negative log-likelihood per patient),
# so it is the quantity to read when asking how much a layer informs the model, and McFadden's pseudo-R2
# from a full-data fit is given alongside it as a conventional summary.
order = ['1. clinical', '2. + BRAF V600E', '3. + subtype score', '4. + state signatures',
         '5. + subtype and signatures']
dif = []
for endpoint in ['N1', 'N1_strict']:
    y, blocks, pop = design(endpoint)
    for a, b in [(0, 1), (1, 2), (2, 3), (2, 4), (3, 4)]:
        pa, pb = preds[(endpoint, order[a])], preds[(endpoint, order[b])]
        da = [roc_auc_score(y, pb[r]) - roc_auc_score(y, pa[r]) for r in range(N_REPEATS)]
        dl = [log_loss(y, pb[r]) - log_loss(y, pa[r]) for r in range(N_REPEATS)]
        dif.append(dict(endpoint=endpoint, added=order[b], over=order[a],
                        delta_AUROC=float(np.mean(da)),
                        delta_AUROC_lo=float(np.percentile(da, 2.5)),
                        delta_AUROC_hi=float(np.percentile(da, 97.5)),
                        delta_log_loss=float(np.mean(dl)),
                        delta_log_loss_lo=float(np.percentile(dl, 2.5)),
                        delta_log_loss_hi=float(np.percentile(dl, 97.5)),
                        repeats_improving_AUROC=int(np.sum(np.array(da) > 0)),
                        repeats_improving_log_loss=int(np.sum(np.array(dl) < 0))))
D = pd.DataFrame(dif)
D.to_csv(f'{OUT}/table_ladder_increments.tsv', sep='\t', index=False)
print('\n=== what each rung adds, with uncertainty across repeats ===')
print('Negative delta_log_loss is an improvement. Increments are differences, never ratios.')
print(D.round(4).to_string(index=False))

# McFadden pseudo-R2 on the full data, as a likelihood-scale summary of each layer
mcf = []
for endpoint in ['N1', 'N1_strict']:
    y, blocks, pop = design(endpoint)
    null_ll = None
    for name in order:
        X = blocks[name].astype(float)
        X = X.fillna(X.median())
        Xs = (X - X.mean()) / X.std().replace(0, 1)
        try:
            r = sm.Logit(y.values, sm.add_constant(Xs.values)).fit_regularized(
                alpha=1.0, disp=0) if Xs.shape[1] > 10 else sm.Logit(
                y.values, sm.add_constant(Xs.values)).fit(disp=0)
            ll = float(r.llf)
            if null_ll is None:
                null_ll = float(sm.Logit(y.values, np.ones((len(y), 1))).fit(disp=0).llf)
            mcf.append(dict(endpoint=endpoint, model=name, n_predictors=Xs.shape[1],
                            log_likelihood=ll, mcfadden_R2=1 - ll / null_ll))
        except Exception as e:
            mcf.append(dict(endpoint=endpoint, model=name, n_predictors=Xs.shape[1],
                            log_likelihood=np.nan, mcfadden_R2=np.nan))
MC = pd.DataFrame(mcf)
MC.to_csv(f'{OUT}/table_mcfadden.tsv', sep='\t', index=False)
print('\n=== McFadden pseudo-R2, full-data fit (ridge-penalised where >10 predictors) ===')
print('In-sample and therefore optimistic for the 108-predictor models; given for scale, not comparison.')
print(MC.round(4).to_string(index=False))

json.dump(dict(n_splits=N_SPLITS, n_repeats=N_REPEATS,
               ladder=L.round(4).to_dict('records'), increments=D.round(4).to_dict('records'),
               mcfadden=MC.round(4).to_dict('records'),
               note='Standardisation and the ridge penalty are fitted inside training folds only. '
                    'Increments are reported as differences; a ratio of AUROC differences is not a '
                    'ratio of information content.'),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary written ===')
