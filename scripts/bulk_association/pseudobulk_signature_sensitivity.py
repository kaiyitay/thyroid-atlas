"""The whole central analysis repeated with patient-level pseudobulk markers.

The frozen cell-level signatures stay primary; this is the parallel sensitivity analysis agreed at
planning, run across every central analysis. The primary definition was NOT chosen on which gives
more significant associations, and the comparison is reported whichever way it falls.

  A  Nodal associations and subtype adjustment for all 103 states, under both marker definitions, on
     the same patients and with the same single multiple-testing family.
  B  The across-state statistic under both definitions.
  C  Agreement between the two, per state.
  D  Whether disagreement is patient dominance: for each state, how concentrated its cells are
     across patients and datasets is computed from the atlas and tested against the size of the
     disagreement. Cell-level markers weight every cell equally, so a state whose cells come mostly
     from one patient can have markers driven by that patient; pseudobulk markers weight patients
     equally and should not.

Output: results/v4_pseudobulk/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, fit_logit, fdr, FastScorer, signature_sets

OUT = f'{ROOT}/results/v4_pseudobulk'
os.makedirs(OUT, exist_ok=True)
MIN_LOGOR = 0.10
T = TCGA()
F = FastScorer(T.Et)

SETS = signature_sets()[0]                 # (sets, tracked, kind, compartment)
CELL = SETS['cell_v3c']
PB = json.load(open(f'{ROOT}/results/v3_states/pseudobulk_markers/state_signatures_pseudobulk.json'))
NM = json.load(open(f'{ROOT}/results/v3_fna/inputs/state_names.json'))
PBN = {NM.get(k, k): v for k, v in PB.items()}
STATES = [k for k in T.states if k in PBN]
print(f'states with both marker definitions: {len(STATES)} of {len(T.states)}')
overlap = [len(set(CELL[k]) & set(PBN[k])) / len(set(CELL[k]) | set(PBN[k])) for k in STATES]
print(f'median Jaccard overlap between the two marker sets: {np.median(overlap):.3f} '
      f'(range {min(overlap):.2f} to {max(overlap):.2f})')

pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUB = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(T.Et.index)


def run(endpoint, sigs, label):
    pop = T.population(endpoint, SUB.rename('subtype'))
    y = T.nodal[endpoint].reindex(pop)
    cov = T.COV.reindex(pop)
    sc = (SUB.reindex(pop) / SUB.reindex(pop).std()).rename('subtype')
    rec = []
    for k in STATES:
        v = pd.Series(F.score(F.cols(sigs[k])), index=F.index).reindex(pop)
        x = (v / (v.std() or 1)).rename('x')
        f0, _ = fit_logit(y, pd.concat([cov, x], axis=1))
        f1, _ = fit_logit(y, pd.concat([cov, sc, x], axis=1))
        rec.append(dict(state=k, compartment=T.cmp[k], n_genes=len(F.cols(sigs[k])),
                        logOR_base=f0.params['x'] if f0 is not None else np.nan,
                        p_base=f0.pvalues['x'] if f0 is not None else np.nan,
                        logOR_adj=f1.params['x'] if f1 is not None else np.nan,
                        p_adj=f1.pvalues['x'] if f1 is not None else np.nan,
                        r_state_subtype=stats.spearmanr(v, SUB.reindex(pop),
                                                        nan_policy='omit')[0]))
    A = pd.DataFrame(rec).set_index('state')
    A['FDR_base'], A['FDR_adj'] = fdr(A.p_base), fdr(A.p_adj)
    big = A.logOR_base.abs() >= MIN_LOGOR
    A['relative_attenuation_pct'] = np.where(big, 100 * (1 - A.logOR_adj / A.logOR_base), np.nan)
    A['marker_definition'], A['endpoint'] = label, endpoint
    ok = A.logOR_base.notna() & A.r_state_subtype.notna()
    rho = float(stats.spearmanr(A.logOR_base[ok], A.r_state_subtype[ok])[0])
    sig = A[A.FDR_base < 0.05]
    return A, dict(marker_definition=label, endpoint=endpoint, n=len(pop),
                   n_pos=int(y.sum()), n_states=len(A), across_state_rho=rho,
                   base_significant=int((A.FDR_base < 0.05).sum()),
                   adjusted_significant=int((A.FDR_adj < 0.05).sum()),
                   median_abs_OR_base=float(np.exp(sig.logOR_base.abs().median())) if len(sig) else np.nan,
                   median_attenuation_pct=float(sig.relative_attenuation_pct.median()) if len(sig) else np.nan,
                   pct_attenuated_over_50=float(100 * (sig.relative_attenuation_pct.dropna() > 50).mean())
                   if len(sig) else np.nan,
                   median_r_state_subtype=float(A.r_state_subtype.median()))


ALL, SUMM, TAB = [], [], {}
for ep in ['N1', 'N1_strict']:
    for label, sigs in [('cell-level (primary)', CELL), ('patient-level pseudobulk', PBN)]:
        A, s = run(ep, sigs, label)
        TAB[(ep, label)] = A
        ALL.append(A)
        SUMM.append(s)
pd.concat(ALL).to_csv(f'{OUT}/table_both_definitions_all_states.tsv', sep='\t')
SM = pd.DataFrame(SUMM)
SM.to_csv(f'{OUT}/table_definition_summary.tsv', sep='\t', index=False)
print('\n=== A+B. the central analysis under both marker definitions ===')
print(SM.round(4).to_string(index=False))

# ---------------------------------------------------------------- C. per-state agreement
print('\n=== C. per-state agreement ===')
agr = []
for ep in ['N1', 'N1_strict']:
    a = TAB[(ep, 'cell-level (primary)')]
    b = TAB[(ep, 'patient-level pseudobulk')]
    both = a.index.intersection(b.index)
    agr.append(dict(endpoint=ep, n_states=len(both),
                    spearman_logOR=float(stats.spearmanr(a.logOR_base[both], b.logOR_base[both],
                                                         nan_policy='omit')[0]),
                    spearman_r_subtype=float(stats.spearmanr(a.r_state_subtype[both],
                                                             b.r_state_subtype[both],
                                                             nan_policy='omit')[0]),
                    same_direction_pct=float(100 * (np.sign(a.logOR_base[both]) ==
                                                    np.sign(b.logOR_base[both])).mean()),
                    both_significant=int(((a.FDR_base[both] < 0.05) &
                                          (b.FDR_base[both] < 0.05)).sum()),
                    only_cell_level=int(((a.FDR_base[both] < 0.05) &
                                         (b.FDR_base[both] >= 0.05)).sum()),
                    only_pseudobulk=int(((a.FDR_base[both] >= 0.05) &
                                         (b.FDR_base[both] < 0.05)).sum())))
AG = pd.DataFrame(agr)
AG.to_csv(f'{OUT}/table_agreement.tsv', sep='\t', index=False)
print(AG.round(4).to_string(index=False))

# ---------------------------------------------------------------- D. patient dominance
cells = pd.read_parquet(f'{ROOT}/results/v3_figures/data/cells.parquet',
                        columns=['patient', 'dataset', 'state', 'treated', 'tissue'])
cells = cells[(~cells.treated.astype(bool)) & (cells.tissue == 'primary') & cells.state.notna()]
cells['state'] = cells.state.astype(str)
sid = lambda k: k.split(' ')[0]
BACK = {sid(k): k for k in STATES}
cells = cells[cells.state.isin(BACK)]


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


dom = []
for s, g in cells.groupby('state'):
    pc = g.patient.value_counts()
    dc = g.dataset.value_counts()
    dom.append(dict(state=BACK[s], n_cells=len(g), n_patients=len(pc),
                    top_patient_share=float(pc.iloc[0] / len(g)),
                    patient_gini=gini(pc.values),
                    top_dataset_share=float(dc.iloc[0] / len(g))))
DOM = pd.DataFrame(dom).set_index('state')
DOM.to_csv(f'{OUT}/table_patient_dominance.tsv', sep='\t')
print('\n=== D. is disagreement driven by patient dominance? ===')
print(f'across {len(DOM)} states: median top-patient share {DOM.top_patient_share.median():.3f}, '
      f'median patient Gini {DOM.patient_gini.median():.3f}')
rows = []
for ep in ['N1', 'N1_strict']:
    a = TAB[(ep, 'cell-level (primary)')]
    b = TAB[(ep, 'patient-level pseudobulk')]
    both = DOM.index.intersection(a.index).intersection(b.index)
    disc = (a.logOR_base[both] - b.logOR_base[both]).abs()
    for metric in ['top_patient_share', 'patient_gini', 'top_dataset_share']:
        r = stats.spearmanr(DOM.loc[both, metric], disc, nan_policy='omit')
        rows.append(dict(endpoint=ep, concentration_metric=metric, n_states=len(both),
                         spearman_with_disagreement=float(r[0]), p=float(r[1])))
    # marker overlap as a second route to the same question
    ov = pd.Series({k: len(set(CELL[k]) & set(PBN[k])) / len(set(CELL[k]) | set(PBN[k]))
                    for k in both})
    r = stats.spearmanr(ov, disc, nan_policy='omit')
    rows.append(dict(endpoint=ep, concentration_metric='marker overlap (Jaccard)',
                     n_states=len(both), spearman_with_disagreement=float(r[0]), p=float(r[1])))
DD = pd.DataFrame(rows)
DD.to_csv(f'{OUT}/table_dominance_vs_disagreement.tsv', sep='\t', index=False)
print(DD.round(4).to_string(index=False))

json.dump(dict(n_states=len(STATES), median_marker_jaccard=float(np.median(overlap)),
               summary=SM.round(4).to_dict('records'),
               agreement=AG.round(4).to_dict('records'),
               dominance_vs_disagreement=DD.round(4).to_dict('records'),
               median_top_patient_share=float(DOM.top_patient_share.median())),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary written ===')
