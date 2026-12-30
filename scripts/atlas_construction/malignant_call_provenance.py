"""Provenance of the inferred malignant thyrocytes, and what the quality filter removed.

(a) Accounting. Leiden on the untreated malignant compartment produced twenty labels, Malignant_0
    to Malignant_19, of which sixteen were retained as states. The "1,496 CNV-confirmed untreated
    malignant cells" counts only the CNV-positive cells inside those sixteen; the untreated
    malignant compartment contains 2,914 CNV-positive cells in total.

(b) Provenance. Which datasets and patients contribute the CNV-supported cells, with the per-sample
    reference-cell counts and correlation thresholds the CNV call used.

(c) What the quality filter removed, and whether it removed a phenotype rather than noise. All four
    discarded labels were replicated and robust, and were discarded only for low transcriptional
    complexity; one of them, Malignant_3, has the highest CNV-positive rate of any malignant label.

(d) Sensitivity. The four discarded signatures go through the same nodal-association and
    subtype-adjustment models as the retained states, so the effect of the exclusion can be read
    rather than assumed.

Output: results/v4_malignant/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, fit_logit, FastScorer

OUT = f'{ROOT}/results/v4_malignant'
os.makedirs(OUT, exist_ok=True)
MIN_LOGOR = 0.10
T = TCGA()

CELLS = pd.read_parquet(f'{ROOT}/results/v3_figures/data/cells.parquet',
                        columns=['dataset', 'sample', 'patient', 'tissue', 'treated', 'state',
                                 'cnv_pos', 'cnv_corr', 'malignant', 'n_genes'])
ST = pd.read_csv(f'{ROOT}/results/v3_states/table_states_Malignant.tsv', sep='\t')
VAL = pd.read_csv(f'{ROOT}/results/v3_malignant/validation/table_malignant_validation.tsv', sep='\t')
PER = pd.read_csv(f'{ROOT}/results/v3_malignant/table_cnv_per_patient.tsv', sep='\t')
KEPT = set(VAL.state)
DROPPED = sorted(set(ST.state) - KEPT)

# ---------------------------------------------------------------- (a) accounting
# The anaplastic compartment (Malignant_ATC_*) was clustered separately and is not one of the 16 PTC
# malignant states, so it is reported apart rather than folded into this accounting.
LABELS = set(ST.state)
untr = CELLS[~CELLS.treated.astype(bool)]
atc = untr[untr.state.astype(str).str.startswith('Malignant_ATC')]
mal = untr[untr.state.astype(str).isin(LABELS)].copy()
mal['retained'] = mal.state.astype(str).isin(KEPT)
acct = dict(
    leiden_labels=int(mal.state.nunique()),
    labels_retained_as_states=len(KEPT), labels_discarded=len(DROPPED),
    discarded_labels=DROPPED,
    untreated_malignant_cells=int(len(mal)),
    cells_in_retained_states=int(mal.retained.sum()),
    cells_in_discarded_labels=int((~mal.retained).sum()),
    cnv_positive_untreated_total=int(mal.cnv_pos.astype(bool).sum()),
    cnv_positive_in_retained_states=int((mal.cnv_pos.astype(bool) & mal.retained).sum()),
    cnv_positive_in_discarded_labels=int((mal.cnv_pos.astype(bool) & ~mal.retained).sum()),
)
acct['anaplastic_compartment_untreated_cells'] = int(len(atc))
acct['anaplastic_compartment_cnv_positive'] = int(atc.cnv_pos.astype(bool).sum())
acct['manuscript_1496_is'] = 'CNV-positive cells inside the 16 retained PTC malignant states'
print('=== (a) malignant-compartment accounting ===')
print(json.dumps(acct, indent=1))
assert acct['cnv_positive_in_retained_states'] == int(VAL.cnv_confirmed.sum()), 'does not reconcile'

# ---------------------------------------------------------------- (b) provenance
cnv = mal[mal.cnv_pos.astype(bool)]
prov = cnv.groupby('dataset').agg(cnv_cells=('state', 'size'), patients=('patient', 'nunique'),
                                  samples=('sample', 'nunique')).reset_index()
prov['cnv_cells_in_retained_states'] = cnv[cnv.retained].groupby('dataset').size().reindex(
    prov.dataset).fillna(0).astype(int).values
prov['pct_of_all_cnv_cells'] = (100 * prov.cnv_cells / len(cnv)).round(1)
prov = prov.sort_values('cnv_cells', ascending=False)
prov.to_csv(f'{OUT}/table_cnv_provenance_by_dataset.tsv', sep='\t', index=False)
print('\n=== (b) which datasets contribute the CNV-supported untreated malignant cells ===')
print(prov.to_string(index=False))

pp = cnv.groupby(['dataset', 'patient']).agg(cnv_cells=('state', 'size')).reset_index()
pp['cnv_cells_in_retained_states'] = cnv[cnv.retained].groupby(['dataset', 'patient']).size().reindex(
    pd.MultiIndex.from_frame(pp[['dataset', 'patient']])).fillna(0).astype(int).values
pp = pp.sort_values('cnv_cells', ascending=False)
pp.to_csv(f'{OUT}/table_cnv_provenance_by_patient.tsv', sep='\t', index=False)
print(f'\npatients contributing CNV-supported cells: {len(pp)}')
print(f'top 5 patients hold {100 * pp.cnv_cells.head(5).sum() / len(cnv):.1f}% of them; '
      f'top 10, {100 * pp.cnv_cells.head(10).sum() / len(cnv):.1f}%')
print(pp.head(10).to_string(index=False))

# per-sample reference cells and thresholds actually used by the CNV call
ran = PER[PER.note.isna() | (PER.note == '')].copy() if 'note' in PER.columns else PER.copy()
thr = ran[['patient', 'dataset', 'n_thyrocytes', 'n_ref', 'corr_thr']].copy()
thr.to_csv(f'{OUT}/table_cnv_thresholds_by_patient.tsv', sep='\t', index=False)
print('\n=== per-patient CNV reference counts and correlation thresholds ===')
print(f'patients with a CNV call attempted: {len(PER)}; completed: {len(ran)}; '
      f'skipped for too few cells: {int((PER.note.astype(str).str.contains("too few")).sum())}')
if len(thr):
    print(thr.describe().loc[['count', 'min', '50%', 'max']].round(3).to_string())

# ---------------------------------------------------------------- (c) what the filter removed
q = ST[['state', 'n_cells', 'median_genes', 'median_contam', 'median_ribo', 'replicated',
        'robust_state', 'dominated', 'low_quality', 'tier']].copy()
g0, c0, r0 = ST.median_genes.median(), ST.median_contam.median(), ST.median_ribo.median()
q['complexity_threshold'] = round(0.6 * g0)
q['fails_complexity'] = q.median_genes < 0.6 * g0
cnvrate = mal.groupby(mal.state.astype(str)).cnv_pos.mean().mul(100)
q['cnv_positive_pct'] = q.state.map(cnvrate).round(2)
q['retained'] = q.state.isin(KEPT)
q = q.sort_values('cnv_positive_pct', ascending=False)
q.to_csv(f'{OUT}/table_malignant_label_quality.tsv', sep='\t', index=False)
print('\n=== (c) the quality filter, and the CNV rate of what it removed ===')
print(f'compartment median genes {g0:.0f}; a label is low-quality below 0.6x that, i.e. {0.6 * g0:.0f}')
print(q[['state', 'n_cells', 'median_genes', 'cnv_positive_pct', 'replicated', 'robust_state',
         'low_quality', 'retained']].to_string(index=False))
print('\nall four discarded labels were replicated and robust; they failed only the complexity filter.')
print(f'CNV-positive rate: discarded labels {100 * cnv[~cnv.retained].shape[0] / (~mal.retained).sum():.2f}%, '
      f'retained states {100 * cnv[cnv.retained].shape[0] / mal.retained.sum():.2f}%')
rs = stats.spearmanr(q.median_genes, q.cnv_positive_pct)
print(f'across the 20 labels, transcriptional complexity vs CNV-positive rate: '
      f'Spearman {rs[0]:.3f} (p = {rs[1]:.4f})')

# ---------------------------------------------------------------- (d) sensitivity in TCGA
MK = json.load(open(f'{ROOT}/results/v3_states/state_markers_v3c.json'))
pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
score = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(T.Et.index)
F = FastScorer(T.Et)
rows = []
for ep in ['N1', 'N1_strict']:
    pop = T.population(ep, score.rename('subtype'))
    y = T.nodal[ep].reindex(pop)
    cov = T.COV.reindex(pop)
    sc = (score.reindex(pop) / score.reindex(pop).std()).rename('subtype')
    for s in DROPPED:
        if s not in MK:
            continue
        v = pd.Series(F.score(F.cols(MK[s])), index=F.index).reindex(pop)
        x = (v / (v.std() or 1)).rename('x')
        f0, _ = fit_logit(y, pd.concat([cov, x], axis=1))
        f1, _ = fit_logit(y, pd.concat([cov, sc, x], axis=1))
        if f0 is None or f1 is None:
            continue
        ci0, ci1 = f0.conf_int().loc['x'], f1.conf_int().loc['x']
        rows.append(dict(endpoint=ep, discarded_label=s, n=len(pop), n_genes=len(F.cols(MK[s])),
                         OR_base=np.exp(f0.params['x']), lo_base=np.exp(ci0[0]), hi_base=np.exp(ci0[1]),
                         p_base=f0.pvalues['x'],
                         OR_adj=np.exp(f1.params['x']), lo_adj=np.exp(ci1[0]), hi_adj=np.exp(ci1[1]),
                         p_adj=f1.pvalues['x'],
                         relative_attenuation_pct=100 * (1 - f1.params['x'] / f0.params['x'])
                         if abs(f0.params['x']) >= MIN_LOGOR else np.nan,
                         r_state_subtype=stats.spearmanr(v, score.reindex(pop),
                                                         nan_policy='omit')[0]))
SENS = pd.DataFrame(rows)
SENS.to_csv(f'{OUT}/table_discarded_label_associations.tsv', sep='\t', index=False)
print('\n=== (d) the four discarded labels put through the same TCGA models ===')
print('P values are nominal; these four were not part of the 103-state multiple-testing family.')
print(SENS.round(4).to_string(index=False))
print('\nIf none shows an association that survives subtype adjustment, excluding them did not hide a')
print('subtype-independent programme, and the central result does not depend on the quality filter.')

json.dump(dict(accounting=acct,
               provenance_by_dataset=prov.to_dict('records'),
               n_patients_contributing_cnv_cells=int(len(pp)),
               top5_patient_share_pct=round(100 * pp.cnv_cells.head(5).sum() / len(cnv), 1),
               complexity_threshold=float(0.6 * g0),
               complexity_vs_cnv_spearman=float(rs[0]), complexity_vs_cnv_p=float(rs[1]),
               discarded_label_associations=SENS.round(4).to_dict('records')),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary written ===')
