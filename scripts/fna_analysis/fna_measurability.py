"""FNA signature measurability in bulk aspirates; measurability, not prediction.

The question here is strictly whether a state's genes are detected and
still co-expressed in bulk fine-needle aspirates, so that the programme could in principle be read out.
Nothing here says that a measurable programme, or a detectable subtype, predicts nodal metastasis.

  1  The complete classification of all 103 states, with every class counted, so the accounting closes.
  2  The retention rule as actually implemented, and how much work each of its parts does. The rule is
     stated in the draft as detection AND coordination beyond a matched null AND independence from blood
     and the technical axis; in practice detection excludes almost nothing and the coordination and axis
     filters do the work. That is reported rather than glossed.
  3  Sensitivity of retention to the |rho| < 0.6 technical- and blood-axis cut, which was a chosen value.
  4  Bootstrap over the 20 aspirates, to show how stable the retained set is in a cohort this small.
     The matched null is held fixed while the aspirates are resampled, so this measures the stability of
     the coherence estimate, not of the null.
  5  The 12-state retained composite against all 16 malignant states, reported plainly. Retention
     filtering was never meant to improve discrimination and it does not.

Output: results/v4_fna/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import ROOT, RAW, SEED

OUT = f'{ROOT}/results/v4_fna'
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get('V4_N_BOOT', '1000'))
rng = np.random.default_rng(SEED)

RET = pd.read_csv(f'{ROOT}/results/v3_fna/retention/table_signature_retention.tsv', sep='\t')
S = RET[RET.tier == 'state'].copy()
SIG = json.load(open(f'{ROOT}/results/v3_fna/inputs/state_signatures.json'))
NM = json.load(open(f'{ROOT}/results/v3_fna/inputs/state_names.json'))
SIGN = {NM.get(k, k): v for k, v in SIG.items()}

# ---------------------------------------------------------------- 1. complete classification
cls = S.FNA_readout.value_counts()
print(f'=== 1. complete FNA classification of all {len(S)} states ===')
for k, v in cls.items():
    print(f'  {v:3d}  {k}')
print(f'  {cls.sum():3d}  total')
assert cls.sum() == 103, 'classification does not account for all 103 states'
ret = S[S.FNA_readout == 'retained, lesion/tissue-derived']
print(f'\nthe 57 retained split by how well coordination held: '
      f'{int((ret.coordination == "coordination preserved").sum())} preserved + '
      f'{int((ret.coordination == "coordination attenuated").sum())} attenuated')
S[['signature', 'compartment', 'cls', 'detection', 'coordination', 'tech_dependent',
   'FNA_readout', 'coh_FNA', 'null_FNA', 'r_tech_FNA', 'r_hb_FNA']].to_csv(
    f'{OUT}/table_state_classification.tsv', sep='\t', index=False)

# ---------------------------------------------------------------- 2. what each filter removes
print('\n=== 2. the retention rule as implemented, part by part ===')
f_det = S.detection != 'well detected'
f_coord = S.coordination.isin(['coordination lost', 'not coordinated in tissue'])
f_tech = S.r_tech_FNA.abs() >= 0.6
f_blood = S.r_hb_FNA.abs() >= 0.6
steps = pd.DataFrame([
    dict(criterion='states considered', n_failing=0, n_remaining=len(S)),
    dict(criterion='genes not well detected in aspirates', n_failing=int(f_det.sum()),
         n_remaining=int((~f_det).sum())),
    dict(criterion='coordination lost, or absent in tissue to begin with',
         n_failing=int((f_coord & ~f_det).sum()),
         n_remaining=int((~f_det & ~f_coord).sum())),
    dict(criterion='score follows the technical background axis (|rho| >= 0.6)',
         n_failing=int((f_tech & ~f_det & ~f_coord).sum()),
         n_remaining=int((~f_det & ~f_coord & ~f_tech).sum())),
    dict(criterion='score follows the blood axis (|rho| >= 0.6)',
         n_failing=int((f_blood & ~f_det & ~f_coord & ~f_tech).sum()),
         n_remaining=int((~f_det & ~f_coord & ~f_tech & ~f_blood).sum())),
])
steps.to_csv(f'{OUT}/table_retention_filter_steps.tsv', sep='\t', index=False)
print(steps.to_string(index=False))
print('\nDetection removes almost nothing: the rule is effectively a coordination and axis-independence')
print('rule. The draft should say so rather than leading with detection.')

# ---------------------------------------------------------------- 3. threshold sensitivity
print('\n=== 3. sensitivity to the |rho| < 0.6 axis cut ===')
rows = []
for thr in (0.4, 0.5, 0.6, 0.7, 0.8, 1.01):
    keep = (~f_det) & (~f_coord) & (S.r_tech_FNA.abs() < thr) & (S.r_hb_FNA.abs() < thr)
    rows.append(dict(threshold=thr, n_retained=int(keep.sum()),
                     n_malignant_retained=int((keep & (S.compartment == 'Malignant thyrocyte')).sum())))
TH = pd.DataFrame(rows)
TH.to_csv(f'{OUT}/table_threshold_sensitivity.tsv', sep='\t', index=False)
print(TH.to_string(index=False))
print('(threshold 1.01 means the axis filters are switched off entirely)')

# ---------------------------------------------------------------- 4. bootstrap over the aspirates
fna = pd.read_csv(f'{ROOT}/data/processed/emtab16876_fna_gene_rma.tsv.gz',
                  sep='\t', index_col=0).T
sd = pd.read_csv(f'{RAW}/E-MTAB-16876/E-MTAB-16876.sdrf.txt', sep='\t').set_index('Assay Name')
sd = sd.loc[fna.index]
grp = pd.Series(np.where(sd['Characteristics[disease]'] == 'thyroid cancer',
                         np.where(sd['Characteristics[nodule_punctured]'] == 'yes', 'sampled', 'missed'),
                         'benign'), index=fna.index)
print(f'\n=== 4. bootstrap over the {len(fna)} aspirates ({grp.value_counts().to_dict()}) ===')

Z = ((fna - fna.mean()) / fna.std(ddof=0).replace(0, 1))
gix = {g: i for i, g in enumerate(Z.columns)}
Zv = np.nan_to_num(Z.values)
COLS = {r.signature: [gix[g] for g in SIGN.get(r.signature, []) if g in gix] for r in S.itertuples()}
names = [r.signature for r in S.itertuples() if len(COLS[r.signature]) >= 3]

# The binding criterion is the technical-axis filter, which removes 21 states - more than any other
# part of the rule - so that is what is bootstrapped. The axis is recomputed within each resample, since
# it is itself estimated from these 20 aspirates.
TECH = pd.read_csv(f'{ROOT}/results/v3_fna/retention/fna_technical_axis.tsv',
                   sep='\t', index_col=0).tech_axis.reindex(Z.index)
AX = np.nan_to_num(TECH.values.astype(float))
pass_main = {r.signature: abs(r.r_tech_FNA) < 0.6 for r in S.itertuples()}
hits = pd.Series(0, index=names, dtype=float)
for _ in range(N_BOOT):
    take = rng.choice(len(Zv), len(Zv), replace=True)
    M, a = Zv[take], AX[take]
    if np.std(a) == 0:
        continue
    for n in names:
        sc = M[:, COLS[n]].mean(1)
        if np.std(sc) == 0:
            continue
        r = abs(stats.spearmanr(sc, a)[0])
        if np.isfinite(r) and r < 0.6:
            hits[n] += 1
hits = (hits / N_BOOT).rename('bootstrap_pass_frequency')
BS = pd.DataFrame(hits).join(S.set_index('signature')[['compartment', 'r_tech_FNA', 'FNA_readout']])
BS['retained_in_main_analysis'] = BS.FNA_readout == 'retained, lesion/tissue-derived'
BS['passes_axis_filter_in_main'] = [pass_main.get(i, np.nan) for i in BS.index]
BS.to_csv(f'{OUT}/table_bootstrap_retention.tsv', sep='\t')
npass = BS.bootstrap_pass_frequency
print(f'technical-axis filter, bootstrapped over the {len(Zv)} aspirates ({N_BOOT} resamples):')
print(f'  median pass frequency, states that pass it in the main analysis: '
      f'{npass[BS.passes_axis_filter_in_main == True].median():.2f}')
print(f'  median pass frequency, states that fail it in the main analysis: '
      f'{npass[BS.passes_axis_filter_in_main == False].median():.2f}')
unstable = BS[(BS.passes_axis_filter_in_main == True) & (npass < 0.8)]
print(f'  states passing in the main analysis but in under 80% of resamples: {len(unstable)} of '
      f'{int((BS.passes_axis_filter_in_main == True).sum())}')
borderline = BS[(npass > 0.2) & (npass < 0.8)]
print(f'  states whose classification is unstable (pass frequency between 20% and 80%): {len(borderline)}')
if len(borderline):
    print(borderline[['compartment', 'r_tech_FNA', 'bootstrap_pass_frequency',
                      'passes_axis_filter_in_main']].sort_values('bootstrap_pass_frequency')
          .head(12).to_string())

# ---------------------------------------------------------------- 5. composite comparison
mal = S[S.compartment == 'Malignant thyrocyte']
retained_mal = mal[mal.FNA_readout == 'retained, lesion/tissue-derived'].signature.tolist()
all_mal = mal.signature.tolist()
y = (grp == 'sampled').astype(int)[grp != 'missed']


def composite(sigs):
    cols = [c for n in sigs for c in COLS.get(n, [])]
    if not cols:
        return None
    sc = pd.Series(Zv[:, cols].mean(1), index=Z.index)
    return sc.reindex(y.index)


comp = []
for label, sigs in [(f'retained malignant states ({len(retained_mal)})', retained_mal),
                    (f'all malignant states ({len(all_mal)})', all_mal)]:
    sc = composite(sigs)
    if sc is None:
        continue
    comp.append(dict(composite=label, n_states=len(sigs), n_samples=int(len(y)),
                     AUROC_sampled_vs_benign=float(roc_auc_score(y, sc)),
                     p=float(stats.mannwhitneyu(sc[y == 1], sc[y == 0]).pvalue)))
CO = pd.DataFrame(comp)
CO.to_csv(f'{OUT}/table_composite_comparison.tsv', sep='\t', index=False)

# Per-sample scores for every malignant state on the sampled-vs-benign set, so Fig. 7c can show the
# 14 aspirates themselves rather than a summary bar. Nothing above is changed by this.
rows, per = [], []
for sig in all_mal:
    cols = COLS.get(sig, [])
    if not cols:
        continue
    sc = pd.Series(Zv[:, cols].mean(1), index=Z.index).reindex(y.index)
    per.append(dict(signature=sig, n_genes=len(cols),
                    retained=sig in retained_mal,
                    AUROC_sampled_vs_benign=float(roc_auc_score(y, sc)),
                    p=float(stats.mannwhitneyu(sc[y == 1], sc[y == 0]).pvalue)))
    for smp, v in sc.items():
        rows.append(dict(signature=sig, sample=smp,
                         group='sampled' if y[smp] == 1 else 'benign', score=float(v)))
pd.DataFrame(per).sort_values('AUROC_sampled_vs_benign', ascending=False).to_csv(
    f'{OUT}/table_malignant_state_auroc.tsv', sep='\t', index=False)
pd.DataFrame(rows).to_csv(f'{OUT}/table_malignant_state_scores.tsv', sep='\t', index=False)
print(f'per-state AUROC written for {len(per)} malignant states on {int(len(y))} aspirates')
print('\n=== 5. retained-state composite against all malignant states ===')
print(CO.round(4).to_string(index=False))
print('\nRetention filtering selects programmes that can be measured; it is not a feature-selection step')
print('for discrimination, and it does not improve it. Retention and discrimination were also assessed in')
print('the same 20 aspirates, so neither is independently validated here.')

json.dump(dict(classification=cls.to_dict(),
               retained_total=int(len(ret)),
               retained_preserved=int((ret.coordination == 'coordination preserved').sum()),
               retained_attenuated=int((ret.coordination == 'coordination attenuated').sum()),
               filter_steps=steps.to_dict('records'),
               threshold_sensitivity=TH.to_dict('records'),
               n_boot=N_BOOT,
               bootstrap_median_pass_if_passes=float(npass[BS.passes_axis_filter_in_main == True].median()),
               bootstrap_median_pass_if_fails=float(npass[BS.passes_axis_filter_in_main == False].median()),
               n_unstable_classification=int(len(borderline)),
               composites=CO.round(4).to_dict('records')),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary written ===')
