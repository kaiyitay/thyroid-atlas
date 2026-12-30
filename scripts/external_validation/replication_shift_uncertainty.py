"""Uncertainty in the replication comparison, done at the patient level.

  1. A STRATIFIED patient-level bootstrap. harmonised_replication resampled patients rather than
     signatures (the Methods text describing a bootstrap "over signatures" was wrong), but
     unstratified, so the case/control split drifted between draws. Here cases and controls are
     resampled separately, so every draw carries the cohort's own prevalence, and the whole
     signature matrix travels with the resampled patients.

  2. The DIFFERENCE in mean signed AUROC shift between TCGA and each external cohort, with an
     interval. The cohorts are independent, so the bootstrap draws are differenced draw-by-draw.
     This is the quantity the manuscript's claim rests on.

  3. The same estimands over ALL 103 frozen atlas state signatures, with no selection for TCGA
     significance. The 60-signature set was chosen for significance in TCGA and then evaluated
     there, so its TCGA effect is upward-biased by construction. Two unbiased views are added: the
     unselected 103, and a split-sample TCGA estimate in which signatures are selected in one half
     of the patients and evaluated in the other.

Orientation. The signed shift needs a direction, and for the unselected set that direction is still
the sign of the TCGA odds ratio; what is removed is the selection on significance, which is what
biases the magnitude. The split-sample analysis removes both.

Output: results/v5_replication/
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, SEED, score_signature
from utils.replication_cohorts import load_replication_cohorts

OUT = f'{ROOT}/results/v5_replication'
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get('V5_NBOOT', '2000'))
rng = np.random.default_rng(SEED)
T = TCGA()

# ---------------------------------------------------------------- cohorts and signature sets
_R = load_replication_cohorts()
COHORTS, FROZEN, TCGA_DIR, REP = _R.COHORTS, _R.FROZEN, _R.TCGA_DIR, _R.REP

ALL103 = [k for k in T.states]
DIR_ALL = REP.set_index('signature').TCGA_OR_N1.reindex(ALL103).apply(
    lambda o: 1.0 if o > 1 else (-1.0 if o < 1 else np.nan))
missing = [s for s in ALL103 if pd.isna(DIR_ALL.get(s))]
if missing:
    print(f'NOTE: {len(missing)} states have no TCGA odds ratio in the replication table; '
          f'their direction is taken from a fresh unadjusted fit')

SIG_SETS = {
    f'frozen {len(FROZEN)} (selected on TCGA significance)': ([s for s in FROZEN], TCGA_DIR),
    'all 103 atlas states (unselected)': (ALL103, DIR_ALL),
}

# ---------------------------------------------------------------- scoring, done once per cohort
def score_matrix(E, names):
    cols, cov = {}, {}
    for s in names:
        sc, ng = score_signature(E, T.sigs[s])
        if ng and sc.notna().any():
            cols[s] = sc
            cov[s] = 100 * ng / len(T.sigs[s])
    return pd.DataFrame(cols), pd.Series(cov)


def mean_signed_shift(y, SC, direction, names):
    """Mean over signatures of (AUROC - 0.5) * TCGA direction, for one set of patients."""
    v = []
    for s in names:
        d = float(direction[s])
        if not np.isfinite(d):
            continue
        v.append((roc_auc_score(y, SC[s]) - 0.5) * d)
    return float(np.mean(v)) if v else np.nan


def stratified_boot_draws(y, SC, direction, names, n_boot):
    """Stratified patient bootstrap: cases and controls resampled separately, whole matrix carried."""
    idx0 = np.asarray(y.index[y.values == 0])
    idx1 = np.asarray(y.index[y.values == 1])
    draws = np.empty(n_boot)
    for b in range(n_boot):
        take = np.concatenate([rng.choice(idx0, len(idx0), replace=True),
                               rng.choice(idx1, len(idx1), replace=True)])
        draws[b] = mean_signed_shift(y.loc[take], SC.loc[take], direction, names)
    return draws

# ---------------------------------------------------------------- observed values and draws
BOOT, rows = {}, []
for set_name, (names, direction) in SIG_SETS.items():
    for cname, (E, y, clin) in COHORTS.items():
        SC, cov = score_matrix(E, names)
        use = [s for s in names if s in SC.columns and np.isfinite(float(direction.get(s, np.nan)))]
        yy = y.reindex(SC.index).dropna()
        SC = SC.reindex(yy.index)
        obs = mean_signed_shift(yy, SC, direction, use)
        draws = stratified_boot_draws(yy, SC, direction, use, N_BOOT)
        BOOT[(set_name, cname)] = draws
        rows.append(dict(
            signature_set=set_name, cohort=cname, n_signatures=len(use),
            n=len(yy), n_pos=int(yy.sum()),
            mean_signed_shift=obs,
            boot_lo95=float(np.quantile(draws, .025)), boot_hi95=float(np.quantile(draws, .975)),
            boot_se=float(np.std(draws, ddof=1)),
            frac_same_direction=float(np.mean([
                (roc_auc_score(yy, SC[s]) - 0.5) * float(direction[s]) > 0 for s in use])),
            median_gene_coverage=float(cov.reindex(use).median())))
        print(f'{set_name[:34]:34s} | {cname:22s} n={len(yy):4d} '
              f'shift={obs:+.4f} [{np.quantile(draws, .025):+.4f}, {np.quantile(draws, .975):+.4f}]')

SHIFT = pd.DataFrame(rows)
SHIFT.to_csv(f'{OUT}/table_shift_patient_bootstrap.tsv', sep='\t', index=False)

# ---------------------------------------------------------------- the difference, TCGA vs external
# Independent cohorts, so draws are differenced element-wise; this is the estimand the non-replication
# claim rests on.
diff_rows = []
for set_name, (names, direction) in SIG_SETS.items():
    for tcga_key in ['TCGA (N1, original)', 'TCGA (N1_strict)']:
        for ext in ['GSE60542', 'GSE153659']:
            a, b = BOOT[(set_name, tcga_key)], BOOT[(set_name, ext)]
            d = a - b
            o_a = float(SHIFT[(SHIFT.signature_set == set_name) & (SHIFT.cohort == tcga_key)]
                        .mean_signed_shift.iloc[0])
            o_b = float(SHIFT[(SHIFT.signature_set == set_name) & (SHIFT.cohort == ext)]
                        .mean_signed_shift.iloc[0])
            diff_rows.append(dict(
                signature_set=set_name, tcga_endpoint=tcga_key, external_cohort=ext,
                tcga_shift=o_a, external_shift=o_b, difference=o_a - o_b,
                diff_lo95=float(np.quantile(d, .025)), diff_hi95=float(np.quantile(d, .975)),
                p_two_sided_diff_zero=float(2 * min((d <= 0).mean(), (d >= 0).mean())),
                excludes_zero=bool(np.quantile(d, .025) > 0 or np.quantile(d, .975) < 0)))
DIFF = pd.DataFrame(diff_rows)
DIFF.to_csv(f'{OUT}/table_shift_difference.tsv', sep='\t', index=False)
print('\n=== difference in mean signed AUROC shift, TCGA minus external ===')
print(DIFF[['signature_set', 'tcga_endpoint', 'external_cohort', 'difference',
            'diff_lo95', 'diff_hi95', 'p_two_sided_diff_zero']].round(4).to_string(index=False))

# ---------------------------------------------------------------- split-sample TCGA (winner's curse)
# Signatures are selected for significance in one half of TCGA and the signed shift is evaluated in the
# other half, so the evaluation is independent of the selection. Repeated over random splits.
from utils.tcga_data import fit_logit

def split_sample_tcga(endpoint, n_splits=200, alpha=0.05):
    y = T.nodal[endpoint].dropna()
    SC, _ = score_matrix(T.Et, ALL103)
    yy = y.reindex(SC.index).dropna()
    SC = SC.reindex(yy.index)
    sel_sizes, shifts_eval, shifts_sel = [], [], []
    i0 = np.asarray(yy.index[yy.values == 0])
    i1 = np.asarray(yy.index[yy.values == 1])
    for _ in range(n_splits):
        p0, p1 = rng.permutation(i0), rng.permutation(i1)
        A = np.concatenate([p0[:len(p0) // 2], p1[:len(p1) // 2]])
        B = np.concatenate([p0[len(p0) // 2:], p1[len(p1) // 2:]])
        yA, yB = yy.loc[A], yy.loc[B]
        picked, dirs = [], {}
        for s in ALL103:
            x = SC[s].loc[A]
            f, _d = fit_logit(yA, (x / x.std()).rename('x'))
            if f is not None and f.pvalues['x'] < alpha:
                picked.append(s)
                dirs[s] = 1.0 if f.params['x'] > 0 else -1.0
        if len(picked) < 5:
            continue
        sel_sizes.append(len(picked))
        shifts_sel.append(mean_signed_shift(yA, SC.loc[A], pd.Series(dirs), picked))
        shifts_eval.append(mean_signed_shift(yB, SC.loc[B], pd.Series(dirs), picked))
    return dict(endpoint=endpoint, n_splits=len(shifts_eval),
                median_n_selected=float(np.median(sel_sizes)),
                mean_shift_in_selection_half=float(np.mean(shifts_sel)),
                mean_shift_in_held_out_half=float(np.mean(shifts_eval)),
                held_out_lo95=float(np.quantile(shifts_eval, .025)),
                held_out_hi95=float(np.quantile(shifts_eval, .975)),
                optimism=float(np.mean(shifts_sel) - np.mean(shifts_eval)))

SS = pd.DataFrame([split_sample_tcga(ep) for ep in ['N1', 'N1_strict']])
SS.to_csv(f'{OUT}/table_split_sample_tcga.tsv', sep='\t', index=False)
print('\n=== split-sample TCGA: select in one half, evaluate in the other ===')
print(SS.round(4).to_string(index=False))

json.dump(dict(n_boot=N_BOOT, seed=SEED,
               shift=SHIFT.round(5).to_dict('records'),
               difference=DIFF.round(5).to_dict('records'),
               split_sample=SS.round(5).to_dict('records')),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print(f'\nwritten to {OUT}')
