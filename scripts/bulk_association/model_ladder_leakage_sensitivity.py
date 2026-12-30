"""Sensitivity of the model-ladder signature arm to full-cohort gene standardisation.

model_ladder_nested builds FastScorer on the full TCGA matrix before any patient splitting, so each
state-signature score is a mean of gene z-scores whose mean and standard deviation come from every
patient in the cohort, held-out patients included. The principal-component rungs of the same ladder
standardise and decompose inside the training patients only, so the two arms are not preprocessed on
the same footing and the matched-dimension comparison between them is panel d of Fig. 6. The
standardisation is unsupervised - it never sees the nodal endpoint - but it is transductive, and
only one arm carries it.

The reported signature arm and training-only arms are fitted on the IDENTICAL resamples (the
module-level generator is drawn in the same order, so the bootstrap samples match), making every
difference paired and attributable to the standardisation alone.

  published       gene z-scores from the full cohort, as the reported ladder computes them
  nested          gene z-scores from the training patients of each split, applied to the held-out
  nested_filter   as nested, and the mean log2(TPM+1) > 0.5 expression filter of load_tcga is also
                  re-applied inside the training patients, so a gene clearing it only on the full
                  cohort leaves the signature

Nothing here changes the reported ladder: it is a sensitivity analysis beside it.

Output: results/v5_ladder_leakage/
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

OUT = f'{ROOT}/results/v5_ladder_leakage'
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
# rungs 4 and 5 are fitted twice, once per signature-scoring mode
BASE_NAMES = ['1. clinical', '2. + BRAF V600E', '3. + subtype score']
MODES = ('published', 'nested', 'nested_filter')
SIG_NAMES = ['4. + state signatures', '5. + subtype and signatures']
NAMES = (BASE_NAMES
         + [f'{n} [{m}]' for n in SIG_NAMES for m in MODES]
         + list(PC_MODELS))

STATE_COLS = {k: F.cols(T.sigs[k]) for k in T.states}


def raw_parts(endpoint):
    pop = T.population(endpoint, SUB.rename('subtype'))
    y = T.nodal[endpoint].reindex(pop).astype(int)
    cov = T.COV.reindex(pop)
    braf = cov['BRAF'].astype(float).rename('BRAF_V600E')
    clin = cov.drop(columns=['BRAF']).astype(float)
    sub = SUB.reindex(pop).rename('subtype')
    sig_pub = pd.DataFrame({k: F.score(STATE_COLS[k]) for k in T.states},
                           index=F.index).reindex(pop).astype(float)
    return y, clin, braf, sub, sig_pub, T.Et.reindex(pop)


def score_nested(E, idx_tr, refilter=False):
    """State signature scores with gene means and SDs taken from the training rows only.

    Identical arithmetic to FastScorer (ddof=0 z-score, mean over the genes present), with the
    training patients as the standardisation sample instead of the whole cohort. With refilter,
    the mean log2(TPM+1) > 0.5 expression filter of load_tcga is also re-applied inside the
    training patients, so a gene that only clears it on the full cohort leaves the signature."""
    A = E.values
    mu = A[idx_tr].mean(0)
    sd = A[idx_tr].std(0, ddof=0)
    sd[sd == 0] = 1.0
    Z = np.nan_to_num((A - mu) / sd)
    keep = None if not refilter else set(np.asarray(E.columns)[mu > 0.5])
    gix = {g: i for i, g in enumerate(E.columns)}
    out = {}
    for k in T.states:
        cols = [gix[g] for g in T.sigs[k] if g in gix and (keep is None or g in keep)]
        out[k] = Z[:, cols].mean(1) if cols else np.full(len(E), np.nan)
    return pd.DataFrame(out, index=E.index)


def fit_pcs(E_tr, E_te, n_max=103):
    mu, sd = E_tr.mean(), E_tr.std().replace(0, 1)
    Ztr = np.nan_to_num(((E_tr - mu) / sd).values)
    Zte = np.nan_to_num(((E_te - mu) / sd).values)
    p = PCA(n_components=min(n_max, Ztr.shape[0] - 1, Ztr.shape[1]),
            svd_solver='randomized', random_state=SEED).fit(Ztr)
    return p.transform(Ztr), p.transform(Zte)


def assemble(idx_tr, idx_te, y, clin, braf, sub, sig_pub, E):
    def imp(df):
        a, b = df.iloc[idx_tr], df.iloc[idx_te]
        med = a.median()
        return a.fillna(med), b.fillna(med)
    ctr, cte = imp(clin)
    btr, bte = imp(braf.to_frame())
    str_, ste = imp(sub.to_frame())
    Ptr, Pte = fit_pcs(E.iloc[idx_tr], E.iloc[idx_te])
    base_tr = pd.concat([ctr, btr, str_], axis=1)
    base_te = pd.concat([cte, bte, ste], axis=1)
    out = {
        '1. clinical': (ctr, cte),
        '2. + BRAF V600E': (pd.concat([ctr, btr], axis=1), pd.concat([cte, bte], axis=1)),
        '3. + subtype score': (base_tr, base_te),
    }
    sig_by_mode = {'published': sig_pub,
                   'nested': score_nested(E, idx_tr),
                   'nested_filter': score_nested(E, idx_tr, refilter=True)}
    for mode, S in sig_by_mode.items():
        gtr, gte = imp(S)
        out[f'4. + state signatures [{mode}]'] = (pd.concat([ctr, btr, gtr], axis=1),
                                                  pd.concat([cte, bte, gte], axis=1))
        out[f'5. + subtype and signatures [{mode}]'] = (pd.concat([base_tr, gtr], axis=1),
                                                        pd.concat([base_te, gte], axis=1))
    for nm, k in PC_MODELS.items():
        kk = min(k, Ptr.shape[1])
        cols = [f'PC{i+1}' for i in range(kk)]
        out[nm] = (pd.concat([base_tr, pd.DataFrame(Ptr[:, :kk], index=base_tr.index, columns=cols)], axis=1),
                   pd.concat([base_te, pd.DataFrame(Pte[:, :kk], index=base_te.index, columns=cols)], axis=1))
    return out


def tune_C(Xtr, ytr, groups, seed):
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
    return roc_auc_score(yte, m.predict_proba(Xte)[:, 1])


RESULTS, INC, CVROWS = [], [], []
for endpoint in ['N1', 'N1_strict']:
    y, clin, braf, sub, sig_pub, E = raw_parts(endpoint)
    yv = y.values
    print(f'\n=== {endpoint}: n={len(y)}, N1={int(yv.sum())} ===', flush=True)

    t0 = time.time()
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    oof = {n: np.full((N_REPEATS, len(y)), np.nan) for n in NAMES}
    for i, (tr, te) in enumerate(cv.split(np.zeros(len(y)), yv)):
        D = assemble(tr, te, y, clin, braf, sub, sig_pub, E)
        for n in NAMES:
            Xtr, Xte = D[n]
            C = tune_C(Xtr, yv[tr], y.index[tr].values, SEED + i)
            m = Pipeline([('s', StandardScaler()),
                          ('m', LogisticRegression(max_iter=4000,
                                                   C=1e6 if C is None else C))]).fit(Xtr, yv[tr])
            oof[n][i // N_SPLITS, te] = m.predict_proba(Xte)[:, 1]
        if (i + 1) % 10 == 0:
            print(f'  nested CV fold {i + 1}/{N_SPLITS * N_REPEATS}  ({time.time() - t0:.0f}s)', flush=True)
    cv_auroc = {n: [roc_auc_score(yv, oof[n][r]) for r in range(N_REPEATS)] for n in NAMES}
    for n in NAMES:
        CVROWS.append(dict(endpoint=endpoint, model=n, cv_AUROC=float(np.mean(cv_auroc[n])),
                           cv_repeat_spread_lo=float(np.percentile(cv_auroc[n], 2.5)),
                           cv_repeat_spread_hi=float(np.percentile(cv_auroc[n], 97.5))))
        print(f'  nested CV  {n:40s} AUROC {np.mean(cv_auroc[n]):.4f}', flush=True)

    t0 = time.time()
    oob = {n: [] for n in NAMES}
    i0, i1 = np.where(yv == 0)[0], np.where(yv == 1)[0]
    for b in range(N_BOOT):
        tr = np.concatenate([rng.choice(i0, len(i0), replace=True),
                             rng.choice(i1, len(i1), replace=True)])
        te = np.setdiff1d(np.arange(len(y)), np.unique(tr))
        if len(te) < 30 or len(np.unique(yv[te])) < 2:
            continue
        D = assemble(tr, te, y, clin, braf, sub, sig_pub, E)
        groups = y.index[tr].values
        for n in NAMES:
            Xtr, Xte = D[n]
            oob[n].append(fit_eval(Xtr, yv[tr], Xte, yv[te], groups, SEED + b))
        if (b + 1) % 25 == 0:
            print(f'  bootstrap {b + 1}/{N_BOOT}  ({time.time() - t0:.0f}s)', flush=True)
    OB = pd.DataFrame(oob)
    OB.insert(0, 'endpoint', endpoint)
    OB.to_csv(f'{OUT}/table_oob_draws_{endpoint}.tsv', sep='\t', index=False)
    for n in NAMES:
        v = OB[n]
        RESULTS.append(dict(endpoint=endpoint, model=n, n_predictors=D[n][0].shape[1],
                            n=len(y), n_pos=int(yv.sum()),
                            cv_AUROC=float(np.mean(cv_auroc[n])), oob_AUROC=float(v.mean()),
                            oob_lo95=float(v.quantile(.025)), oob_hi95=float(v.quantile(.975)),
                            n_oob=len(v)))

    PAIRS = []
    for m in MODES:
        PAIRS += [(f'4. + state signatures [{m}]', '3. + subtype score'),
                  (f'5. + subtype and signatures [{m}]', '3. + subtype score'),
                  (f'5. + subtype and signatures [{m}]', '9. + subtype and 103 PCs (matched)'),
                  (f'5. + subtype and signatures [{m}]', f'4. + state signatures [{m}]')]
    PAIRS += [('6. + subtype and 10 PCs', '3. + subtype score'),
              ('7. + subtype and 20 PCs', '3. + subtype score'),
              ('8. + subtype and 50 PCs', '3. + subtype score'),
              ('9. + subtype and 103 PCs (matched)', '3. + subtype score'),
              ('3. + subtype score', '2. + BRAF V600E'),
              ('2. + BRAF V600E', '1. clinical'),
              ('4. + state signatures [published]', '4. + state signatures [nested]'),
              ('5. + subtype and signatures [published]', '5. + subtype and signatures [nested]'),
              ('4. + state signatures [published]', '4. + state signatures [nested_filter]'),
              ('5. + subtype and signatures [published]', '5. + subtype and signatures [nested_filter]')]
    for a, b_ in PAIRS:
        d = OB[a] - OB[b_]
        dcv = np.array(cv_auroc[a]) - np.array(cv_auroc[b_])
        INC.append(dict(endpoint=endpoint, added=a, over=b_,
                        cv_delta_AUROC=float(dcv.mean()),
                        oob_delta_AUROC=float(d.mean()),
                        oob_lo95=float(d.quantile(.025)), oob_hi95=float(d.quantile(.975)),
                        frac_resamples_improving=float((d > 0).mean()),
                        p_two_sided=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))))

L = pd.DataFrame(RESULTS); L.to_csv(f'{OUT}/table_ladder_leakage.tsv', sep='\t', index=False)
I = pd.DataFrame(INC); I.to_csv(f'{OUT}/table_increments_leakage.tsv', sep='\t', index=False)
pd.DataFrame(CVROWS).to_csv(f'{OUT}/table_cv_repeat_spread_leakage.tsv', sep='\t', index=False)
print('\n=== ladder, published vs training-only signature standardisation ===')
print(L[['endpoint', 'model', 'cv_AUROC', 'oob_AUROC', 'oob_lo95', 'oob_hi95']].round(4).to_string(index=False))
print('\n=== increments ===')
print(I.round(4).to_string(index=False))
json.dump(dict(seed=SEED, n_boot=N_BOOT, n_repeats=N_REPEATS,
               ladder=L.round(5).to_dict('records'), increments=I.round(5).to_dict('records')),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print(f'\nwritten to {OUT}')
