"""Patient-level uncertainty for the predictive increments, and a generic bulk comparator.

(1) PATIENT-LEVEL UNCERTAINTY. The intervals in model_ladder's increment table are percentiles
    across ten repeats of a 5-fold cross-validation: they measure sensitivity to how the data were
    partitioned, not uncertainty from sampling new patients, and are not 95% confidence intervals.
    Here each increment is re-estimated by an out-of-bag bootstrap - patients resampled with
    replacement (stratified on the outcome) to form the training set, every rung fitted on that
    sample, AUROC evaluated on the patients left out. Out-of-bag evaluation is used rather than
    cross-validation inside the resample because duplicated patients would otherwise appear in both
    training and evaluation folds. The spread of the rung differences across resamples is the
    patient-level sampling uncertainty.

    The ridge penalty is fixed at the value selected on the full data rather than re-tuned inside
    every resample; re-tuning would multiply the cost by the size of the penalty grid and does not
    change the comparison between rungs, which all use the same penalty.

(2) A GENERIC BULK COMPARATOR. Whether the 103 atlas programmes carry information a generic
    transcriptomic representation does not is tested by replacing them with leading expression
    principal components at MATCHED dimensionality (103), plus 10, 20 and 50 PCs. The PCs are
    computed on the TCGA expression matrix of the analysis population, so the comparator is fitted
    on the covariance structure it is scored in while the atlas signatures are fixed external
    features: the comparison is generous to the comparator.

Output: results/v5_ladder/
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, SEED, FastScorer

OUT = f'{ROOT}/results/v5_ladder'
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get('V5_N_BOOT', '400'))
N_SPLITS, N_REPEATS = 5, int(os.environ.get('V5_N_REPEATS', '10'))
rng = np.random.default_rng(SEED)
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
    braf = cov['BRAF'].astype(float).rename('BRAF_V600E')
    clin = cov.drop(columns=['BRAF'])
    sub = SUB.reindex(pop).rename('subtype')
    sig = pd.DataFrame({k: F.score(F.cols(T.sigs[k])) for k in T.states},
                       index=F.index).reindex(pop)
    # leading expression PCs on the analysis population (unsupervised; no outcome used)
    Ez = T.Et.reindex(pop)
    Ez = (Ez - Ez.mean()) / Ez.std().replace(0, 1)
    P = PCA(n_components=103, svd_solver='randomized', random_state=SEED).fit_transform(
        np.nan_to_num(Ez.values))
    PCS = {n: pd.DataFrame(P[:, :n], index=pop, columns=[f'PC{i+1}' for i in range(n)])
           for n in (10, 20, 50, 103)}
    base = pd.concat([clin, braf, sub], axis=1)
    blocks = {
        '1. clinical': clin,
        '2. + BRAF V600E': pd.concat([clin, braf], axis=1),
        '3. + subtype score': base,
        '4. + state signatures': pd.concat([clin, braf, sig], axis=1),
        '5. + subtype and signatures': pd.concat([base, sig], axis=1),
        '6. + subtype and 10 PCs': pd.concat([base, PCS[10]], axis=1),
        '7. + subtype and 20 PCs': pd.concat([base, PCS[20]], axis=1),
        '8. + subtype and 50 PCs': pd.concat([base, PCS[50]], axis=1),
        '9. + subtype and 103 PCs (matched)': pd.concat([base, PCS[103]], axis=1),
    }
    return y, {k: v.astype(float).fillna(v.astype(float).median()) for k, v in blocks.items()}, pop


def tuned_C(X, y):
    """Ridge penalty chosen once on the full data; reused in every bootstrap resample."""
    if X.shape[1] <= 10:
        return None
    m = Pipeline([('s', StandardScaler()),
                  ('m', LogisticRegressionCV(Cs=np.logspace(-3, 2, 12), cv=5, max_iter=4000,
                                             scoring='neg_log_loss', penalty='l2',
                                             random_state=SEED))]).fit(X, y)
    return float(m.named_steps['m'].C_[0])


def model(X, C):
    return Pipeline([('s', StandardScaler()),
                     ('m', LogisticRegression(max_iter=4000,
                                              C=1e6 if C is None else C))])


RESULTS, INC, CVROWS = [], [], []
for endpoint in ['N1', 'N1_strict']:
    y, blocks, pop = design(endpoint)
    print(f'\n=== {endpoint}: n={len(y)}, N1={int(y.sum())} ===', flush=True)
    CS = {name: tuned_C(X, y) for name, X in blocks.items()}
    for name, c in CS.items():
        print(f'  penalty for {name:36s} C = {"unpenalised" if c is None else f"{c:.4g}"}', flush=True)

    # ---- repeated CV point estimates, as in model_ladder, for comparability (spread NOT a CI)
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    folds = list(cv.split(np.zeros(len(y)), y.values))
    cv_auroc = {}
    for name, X in blocks.items():
        oof = np.full((N_REPEATS, len(y)), np.nan)
        for i, (tr, te) in enumerate(folds):
            m = model(X, CS[name]).fit(X.iloc[tr], y.iloc[tr])
            oof[i // N_SPLITS, te] = m.predict_proba(X.iloc[te])[:, 1]
        au = [roc_auc_score(y, oof[r]) for r in range(N_REPEATS)]
        cv_auroc[name] = au
        CVROWS.append(dict(endpoint=endpoint, model=name, n_predictors=X.shape[1], n=len(y),
                           cv_AUROC=float(np.mean(au)),
                           cv_repeat_spread_lo=float(np.percentile(au, 2.5)),
                           cv_repeat_spread_hi=float(np.percentile(au, 97.5))))
        print(f'  CV  {name:36s} AUROC {np.mean(au):.4f}', flush=True)

    # ---- out-of-bag bootstrap: patient-level sampling uncertainty
    names = list(blocks)
    oob = {name: [] for name in names}
    i0 = np.where(y.values == 0)[0]
    i1 = np.where(y.values == 1)[0]
    for b in range(N_BOOT):
        tr = np.concatenate([rng.choice(i0, len(i0), replace=True),
                             rng.choice(i1, len(i1), replace=True)])
        te = np.setdiff1d(np.arange(len(y)), np.unique(tr))
        if len(te) < 30 or y.iloc[te].nunique() < 2:
            continue
        for name in names:
            X = blocks[name]
            m = model(X, CS[name]).fit(X.iloc[tr], y.iloc[tr])
            oob[name].append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
        if (b + 1) % 100 == 0:
            print(f'  bootstrap {b + 1}/{N_BOOT}', flush=True)
    OB = pd.DataFrame(oob)
    OB.insert(0, 'endpoint', endpoint)
    OB.to_csv(f'{OUT}/table_oob_draws_{endpoint}.tsv', sep='\t', index=False)
    for name in names:
        v = OB[name]
        RESULTS.append(dict(endpoint=endpoint, model=name, n_predictors=blocks[name].shape[1],
                            n=len(y), n_pos=int(y.sum()),
                            cv_AUROC=float(np.mean(cv_auroc[name])),
                            oob_AUROC=float(v.mean()),
                            oob_lo95=float(v.quantile(.025)), oob_hi95=float(v.quantile(.975)),
                            n_oob=len(v)))

    # ---- increments, differenced within each resample
    PAIRS = [('4. + state signatures', '3. + subtype score'),
             ('5. + subtype and signatures', '3. + subtype score'),
             ('6. + subtype and 10 PCs', '3. + subtype score'),
             ('7. + subtype and 20 PCs', '3. + subtype score'),
             ('8. + subtype and 50 PCs', '3. + subtype score'),
             ('9. + subtype and 103 PCs (matched)', '3. + subtype score'),
             ('5. + subtype and signatures', '9. + subtype and 103 PCs (matched)'),
             ('3. + subtype score', '2. + BRAF V600E'),
             ('2. + BRAF V600E', '1. clinical')]
    for a, b_ in PAIRS:
        d = OB[a] - OB[b_]
        dcv = np.array(cv_auroc[a]) - np.array(cv_auroc[b_])
        INC.append(dict(endpoint=endpoint, added=a, over=b_,
                        cv_delta_AUROC=float(dcv.mean()),
                        cv_repeat_spread_lo=float(np.percentile(dcv, 2.5)),
                        cv_repeat_spread_hi=float(np.percentile(dcv, 97.5)),
                        oob_delta_AUROC=float(d.mean()),
                        oob_lo95=float(d.quantile(.025)), oob_hi95=float(d.quantile(.975)),
                        frac_resamples_improving=float((d > 0).mean()),
                        p_two_sided=float(2 * min((d <= 0).mean(), (d >= 0).mean()))))

L = pd.DataFrame(RESULTS)
L.to_csv(f'{OUT}/table_ladder_with_oob.tsv', sep='\t', index=False)
I = pd.DataFrame(INC)
I.to_csv(f'{OUT}/table_increments_patient_bootstrap.tsv', sep='\t', index=False)
pd.DataFrame(CVROWS).to_csv(f'{OUT}/table_cv_repeat_spread.tsv', sep='\t', index=False)

print('\n=== the ladder, with out-of-bag patient-level intervals ===')
print(L[['endpoint', 'model', 'n_predictors', 'cv_AUROC', 'oob_AUROC', 'oob_lo95',
         'oob_hi95']].round(4).to_string(index=False))
print('\n=== increments: CV repeat spread (NOT a CI) against patient-bootstrap 95% interval ===')
print(I[['endpoint', 'added', 'over', 'cv_delta_AUROC', 'cv_repeat_spread_lo',
         'cv_repeat_spread_hi', 'oob_delta_AUROC', 'oob_lo95', 'oob_hi95',
         'p_two_sided']].round(4).to_string(index=False))

json.dump(dict(seed=SEED, n_boot=N_BOOT, n_repeats=N_REPEATS,
               ladder=L.round(5).to_dict('records'),
               increments=I.round(5).to_dict('records')),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print(f'\nwritten to {OUT}')
