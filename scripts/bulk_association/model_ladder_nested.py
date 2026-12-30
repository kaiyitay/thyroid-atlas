"""The model ladder with every fitted step confined to the training patients.

Supersedes model_ladder_bootstrap, which was correct about the estimand but not about what was
fitted where. The differences, each of which matters for the increment being estimated:

  1. The ridge penalty is tuned INSIDE each training set, never once on all 279 patients.
     model_ladder_bootstrap tuned it on the full data with the outcome and reused it everywhere,
     which favours exactly the rungs carrying many predictors - the signature and
     principal-component models whose increment is the question.
  2. The principal components, the imputation medians and the scaling are fitted on the training
     patients and APPLIED to the held-out ones. model_ladder_bootstrap computed the PCs and the
     medians on the whole analysis population.
  3. Duplicated patients cannot straddle an inner fold. A bootstrap training set contains the same
     patient several times, so the inner tuning split is grouped on patient identity and every copy
     of a patient falls in the same inner fold. Without this the penalty is chosen against copies of
     the patients it is being validated on.
  4. Every rung sees the identical resamples, so the rungs are paired and their difference is a
     within-resample quantity.
  5. AUROCs and the paired differences are recomputed from these draws, with percentile intervals.

Two arms are reported. The out-of-bag bootstrap gives the patient-level sampling uncertainty and is
what the figure shows. The nested cross-validation gives a point estimate comparable with the
earlier tables, with the penalty, PCA, imputation and scaling refitted within each training fold.

Output: results/v5_ladder_nested/
"""
import os, sys, json, time, warnings
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, FastScorer

OUT = f'{ROOT}/results/v5_ladder_nested'
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get('V5_N_BOOT', '400'))
N_SPLITS, N_REPEATS = 5, int(os.environ.get('V5_N_REPEATS', '10'))
CGRID = np.logspace(-3, 2, 12)
rng = np.random.default_rng(SEED)
T = TCGA()
F = FastScorer(T.Et)

pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUB = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(T.Et.index)

PC_MODELS = {'6. + subtype and 10 PCs': 10, '7. + subtype and 20 PCs': 20,
             '8. + subtype and 50 PCs': 50, '9. + subtype and 103 PCs (matched)': 103}
NAMES = ['1. clinical', '2. + BRAF V600E', '3. + subtype score', '4. + state signatures',
         '5. + subtype and signatures'] + list(PC_MODELS)


def raw_parts(endpoint):
    """The pieces each design matrix is assembled from. Nothing here is fitted: the clinical table
    keeps its missing values and the expression matrix is untouched, so imputation and PCA can be
    fitted on training patients only, later."""
    pop = T.population(endpoint, SUB.rename('subtype'))
    y = T.nodal[endpoint].reindex(pop).astype(int)
    cov = T.COV.reindex(pop)
    braf = cov['BRAF'].astype(float).rename('BRAF_V600E')
    clin = cov.drop(columns=['BRAF']).astype(float)
    sub = SUB.reindex(pop).rename('subtype')
    sig = pd.DataFrame({k: F.score(F.cols(T.sigs[k])) for k in T.states},
                       index=F.index).reindex(pop).astype(float)
    return y, clin, braf, sub, sig, T.Et.reindex(pop)


def fit_pcs(E_tr, E_te, n_max=103):
    """PCA fitted on the training rows and applied to the held-out rows. The standardisation that
    precedes it also uses training means and standard deviations only."""
    mu, sd = E_tr.mean(), E_tr.std().replace(0, 1)
    Ztr = np.nan_to_num(((E_tr - mu) / sd).values)
    Zte = np.nan_to_num(((E_te - mu) / sd).values)
    p = PCA(n_components=min(n_max, Ztr.shape[0] - 1, Ztr.shape[1]),
            svd_solver='randomized', random_state=SEED).fit(Ztr)
    return p.transform(Ztr), p.transform(Zte)


def assemble(idx_tr, idx_te, y, clin, braf, sub, sig, E):
    """Every design matrix for one split, with training-only imputation and training-only PCA."""
    def imp(df):
        a, b = df.iloc[idx_tr], df.iloc[idx_te]
        med = a.median()
        return a.fillna(med), b.fillna(med)
    ctr, cte = imp(clin)
    btr, bte = imp(braf.to_frame())
    str_, ste = imp(sub.to_frame())
    gtr, gte = imp(sig)
    Ptr, Pte = fit_pcs(E.iloc[idx_tr], E.iloc[idx_te])
    base_tr = pd.concat([ctr, btr, str_], axis=1)
    base_te = pd.concat([cte, bte, ste], axis=1)
    out = {
        '1. clinical': (ctr, cte),
        '2. + BRAF V600E': (pd.concat([ctr, btr], axis=1), pd.concat([cte, bte], axis=1)),
        '3. + subtype score': (base_tr, base_te),
        '4. + state signatures': (pd.concat([ctr, btr, gtr], axis=1),
                                  pd.concat([cte, bte, gte], axis=1)),
        '5. + subtype and signatures': (pd.concat([base_tr, gtr], axis=1),
                                        pd.concat([base_te, gte], axis=1)),
    }
    for nm, k in PC_MODELS.items():
        kk = min(k, Ptr.shape[1])
        cols = [f'PC{i+1}' for i in range(kk)]
        out[nm] = (pd.concat([base_tr, pd.DataFrame(Ptr[:, :kk], index=base_tr.index, columns=cols)], axis=1),
                   pd.concat([base_te, pd.DataFrame(Pte[:, :kk], index=base_te.index, columns=cols)], axis=1))
    return out


def tune_C(Xtr, ytr, groups, seed):
    """Ridge penalty chosen within this training set, by grouped stratified inner CV on log loss.
    Grouping on patient identity is what keeps duplicated patients out of their own validation fold."""
    if Xtr.shape[1] <= 10:
        return None
    uniq = pd.Series(groups).nunique()
    k = min(5, uniq, int(pd.Series(ytr).value_counts().min()))
    if k < 2:
        return 1.0
    try:
        splits = list(StratifiedGroupKFold(n_splits=k, shuffle=True,
                                           random_state=seed).split(Xtr, ytr, groups))
    except ValueError:
        splits = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(Xtr, ytr))
    best, bestC = np.inf, 1.0
    for C in CGRID:
        tot, nobs = 0.0, 0
        for a, b in splits:
            if len(np.unique(ytr[b])) < 2:
                continue
            m = Pipeline([('s', StandardScaler()),
                          ('m', LogisticRegression(max_iter=4000, C=C))]).fit(Xtr.iloc[a], ytr[a])
            tot += log_loss(ytr[b], m.predict_proba(Xtr.iloc[b])[:, 1], labels=[0, 1]) * len(b)
            nobs += len(b)
        if nobs and tot / nobs < best:
            best, bestC = tot / nobs, C
    return float(bestC)


def fit_eval(Xtr, ytr, Xte, yte, groups, seed):
    C = tune_C(Xtr, ytr, groups, seed)
    m = Pipeline([('s', StandardScaler()),
                  ('m', LogisticRegression(max_iter=4000, C=1e6 if C is None else C))]).fit(Xtr, ytr)
    return roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), (np.nan if C is None else C)


RESULTS, INC, CVROWS, CDRAWS = [], [], [], []
for endpoint in ['N1', 'N1_strict']:
    y, clin, braf, sub, sig, E = raw_parts(endpoint)
    yv = y.values
    print(f'\n=== {endpoint}: n={len(y)}, N1={int(yv.sum())} ===', flush=True)

    # ---------------- nested repeated cross-validation, for the point estimate
    t0 = time.time()
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    oof = {n: np.full((N_REPEATS, len(y)), np.nan) for n in NAMES}
    for i, (tr, te) in enumerate(cv.split(np.zeros(len(y)), yv)):
        D = assemble(tr, te, y, clin, braf, sub, sig, E)
        for n in NAMES:
            Xtr, Xte = D[n]
            C = tune_C(Xtr, yv[tr], y.index[tr].values, SEED + i)
            m = Pipeline([('s', StandardScaler()),
                          ('m', LogisticRegression(max_iter=4000,
                                                   C=1e6 if C is None else C))]).fit(Xtr, yv[tr])
            oof[n][i // N_SPLITS, te] = m.predict_proba(Xte)[:, 1]
        if (i + 1) % 10 == 0:
            print(f'  nested CV fold {i + 1}/{N_SPLITS * N_REPEATS}'
                  f'  ({time.time() - t0:.0f}s)', flush=True)
    cv_auroc = {n: [roc_auc_score(yv, oof[n][r]) for r in range(N_REPEATS)] for n in NAMES}
    for n in NAMES:
        CVROWS.append(dict(endpoint=endpoint, model=n, cv_AUROC=float(np.mean(cv_auroc[n])),
                           cv_repeat_spread_lo=float(np.percentile(cv_auroc[n], 2.5)),
                           cv_repeat_spread_hi=float(np.percentile(cv_auroc[n], 97.5))))
        print(f'  nested CV  {n:36s} AUROC {np.mean(cv_auroc[n]):.4f}', flush=True)

    # ---------------- out-of-bag bootstrap: all rungs on the identical resamples
    t0 = time.time()
    oob = {n: [] for n in NAMES}
    i0, i1 = np.where(yv == 0)[0], np.where(yv == 1)[0]
    for b in range(N_BOOT):
        tr = np.concatenate([rng.choice(i0, len(i0), replace=True),
                             rng.choice(i1, len(i1), replace=True)])
        te = np.setdiff1d(np.arange(len(y)), np.unique(tr))
        if len(te) < 30 or len(np.unique(yv[te])) < 2:
            continue
        D = assemble(tr, te, y, clin, braf, sub, sig, E)
        groups = y.index[tr].values          # patient identity, duplicates included
        for n in NAMES:
            Xtr, Xte = D[n]
            au, C = fit_eval(Xtr, yv[tr], Xte, yv[te], groups, SEED + b)
            oob[n].append(au)
            CDRAWS.append(dict(endpoint=endpoint, model=n, resample=b, C=C))
        if (b + 1) % 25 == 0:
            print(f'  bootstrap {b + 1}/{N_BOOT}  ({time.time() - t0:.0f}s)', flush=True)
    OB = pd.DataFrame(oob)
    OB.insert(0, 'endpoint', endpoint)
    OB.to_csv(f'{OUT}/table_oob_draws_{endpoint}.tsv', sep='\t', index=False)
    for n in NAMES:
        v = OB[n]
        RESULTS.append(dict(endpoint=endpoint, model=n, n_predictors=D[n][0].shape[1],
                            n=len(y), n_pos=int(yv.sum()),
                            cv_AUROC=float(np.mean(cv_auroc[n])),
                            oob_AUROC=float(v.mean()),
                            oob_lo95=float(v.quantile(.025)), oob_hi95=float(v.quantile(.975)),
                            n_oob=len(v)))

    PAIRS = [('4. + state signatures', '3. + subtype score'),
             ('5. + subtype and signatures', '3. + subtype score'),
             ('6. + subtype and 10 PCs', '3. + subtype score'),
             ('7. + subtype and 20 PCs', '3. + subtype score'),
             ('8. + subtype and 50 PCs', '3. + subtype score'),
             ('9. + subtype and 103 PCs (matched)', '3. + subtype score'),
             ('5. + subtype and signatures', '9. + subtype and 103 PCs (matched)'),
             ('5. + subtype and signatures', '4. + state signatures'),
             ('3. + subtype score', '2. + BRAF V600E'),
             ('2. + BRAF V600E', '1. clinical')]
    for a, b_ in PAIRS:
        d = OB[a] - OB[b_]                       # paired within resample
        dcv = np.array(cv_auroc[a]) - np.array(cv_auroc[b_])
        INC.append(dict(endpoint=endpoint, added=a, over=b_,
                        cv_delta_AUROC=float(dcv.mean()),
                        cv_repeat_spread_lo=float(np.percentile(dcv, 2.5)),
                        cv_repeat_spread_hi=float(np.percentile(dcv, 97.5)),
                        oob_delta_AUROC=float(d.mean()),
                        oob_lo95=float(d.quantile(.025)), oob_hi95=float(d.quantile(.975)),
                        frac_resamples_improving=float((d > 0).mean()),
                        p_two_sided=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))))

L = pd.DataFrame(RESULTS); L.to_csv(f'{OUT}/table_ladder_with_oob.tsv', sep='\t', index=False)
I = pd.DataFrame(INC); I.to_csv(f'{OUT}/table_increments_patient_bootstrap.tsv', sep='\t', index=False)
pd.DataFrame(CVROWS).to_csv(f'{OUT}/table_cv_repeat_spread.tsv', sep='\t', index=False)
pd.DataFrame(CDRAWS).to_csv(f'{OUT}/table_tuned_penalties.tsv', sep='\t', index=False)

print('\n=== ladder, everything fitted on training patients only ===')
print(L[['endpoint', 'model', 'cv_AUROC', 'oob_AUROC', 'oob_lo95', 'oob_hi95']].round(4).to_string(index=False))
print('\n=== increments, paired within resample ===')
print(I[['endpoint', 'added', 'over', 'cv_delta_AUROC', 'oob_delta_AUROC', 'oob_lo95', 'oob_hi95',
         'p_two_sided']].round(4).to_string(index=False))
json.dump(dict(seed=SEED, n_boot=N_BOOT, n_repeats=N_REPEATS, C_grid=list(CGRID),
               ladder=L.round(5).to_dict('records'), increments=I.round(5).to_dict('records')),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print(f'\nwritten to {OUT}')
