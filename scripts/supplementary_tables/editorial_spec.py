#!/usr/bin/env python3
"""The editorial pass, as data: what each table is called, what each subsection is called, which
columns are renamed, removed or relabelled, and which blocks go to backup.

Read by `editorial_pass.py`.  Kept separate so the editorial decisions can be reviewed as one
document rather than read out of control flow.

Conventions followed throughout, from the editorial brief:

  * a subsection heading names the columns beneath it, and a caption describes the analysis and its
    units rather than listing the subsections again;
  * `n` is participants or samples, `n_cells` cells, `n_states` states; `n_pos` becomes `n_pN1` only
    for nodal endpoints; `lo`/`hi` become explicit 95% CI bounds; `Unnamed: 0` becomes the
    identifier it holds;
  * no flag is left as an unexplained scientific label.  `robust`, `low-quality`, `verdict`,
    `confirmed`, `frozen`, `audit`, `captured`, `discarded` are replaced by the quantity measured or
    the decision taken (retained / excluded / reassigned);
  * inferred copy-number evidence is called CNV-supported, never CNV-confirmed;
  * excluded rows and discordant findings stay in the table.
"""
import json
import math
import os

import numpy as np
import re
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = f'{ROOT}/results'


def rd(path):
    p = f'{RES}/{path}'
    if not os.path.exists(p) and os.path.exists(p + '.gz'):
        p += '.gz'
    return pd.read_csv(p, sep='\t')


CONTENTS_NOTE = (
    'One tab per table. Each tab opens with its title and legend, then its subsections. '
    'Numerical values underlying the figure panels are in the separate Source Data workbook.')

WORKBOOK_NOTE = 'Supplementary Tables'


# ===================================================================== restored and recomputed data
def brs_agreement():
    """S10c: the direct published-versus-reconstructed agreement the caption promises.

    Already computed by scripts/v3_26_brs_validation.py and quoted in Results
    (Manuscript_v5.md:435-440); it was not carried into the submitted workbook.  Nothing is
    recomputed here: the two existing tables are joined on their subgroup column.
    """
    a = rd('v3_invasion/brs_validation/table_rbrs_vs_published.tsv')
    k = rd('v3_invasion/brs_validation/table_categorical_by_subgroup.tsv')
    d = a.merge(k[['subgroup', 'kappa', 'pct_BRAF_like_published',
                   'pct_BRAF_like_reconstructed']], on='subgroup', how='left')
    d = d.rename(columns={
        'subgroup': 'patient_subgroup', 'n': 'n_patients', 'pearson': 'pearson_r',
        'spearman': 'spearman_rho', 'lins_ccc': 'lins_concordance_correlation',
        'mean_difference': 'mean_difference_reconstructed_minus_published',
        'sd_difference': 'sd_of_difference', 'sign_agreement': 'categorical_agreement',
        'kappa': 'cohens_kappa', 'pct_BRAF_like_published': 'fraction_BRAF_like_published',
        'pct_BRAF_like_reconstructed': 'fraction_BRAF_like_reconstructed'})
    cross = rd('v3_invasion/brs_validation/table_crossfit.tsv').rename(columns={
        'subgroup': 'patient_subgroup', 'n': 'n_patients', 'pearson': 'pearson_r',
        'spearman': 'spearman_rho', 'lins_ccc': 'lins_concordance_correlation',
        'mean_difference': 'mean_difference_reconstructed_minus_published',
        'sd_difference': 'sd_of_difference', 'sign_agreement': 'categorical_agreement'})
    return pd.concat([d, cross], ignore_index=True)


def brs_gene_count_sensitivity():
    """S10c: agreement with the published score at 25, 50, 71, 100 and 200 genes."""
    return rd('v3_invasion/brs_validation/table_gene_count_sensitivity.tsv').rename(columns={
        'subgroup': 'reconstruction', 'n': 'n_patients', 'pearson': 'pearson_r',
        'spearman': 'spearman_rho', 'lins_ccc': 'lins_concordance_correlation',
        'mean_difference': 'mean_difference_reconstructed_minus_published',
        'sd_difference': 'sd_of_difference', 'sign_agreement': 'categorical_agreement',
        'n_genes': 'n_genes_in_reconstruction', 'overlap_with_71': 'n_genes_shared_with_71_gene_score',
        'auroc_RAS_vs_BRAF': 'AUROC_RAS_vs_BRAF_driver', 'kappa_vs_published': 'cohens_kappa'})


def alternative_axis_controls():
    """S10f: the gene-exclusion and alternative-axis controls the caption promises.

    `METHODS_v5.md:886-888` cites these ("Other transcriptional axes - the leading principal
    components of bulk expression and the thyroid differentiation score - were substituted for the
    subtype score ... Every one of these checks is in Supplementary Table S10f"), but they were not
    carried into the submitted workbook.  Joined from two existing tables; no value is recomputed.
    """
    a = rd('v3_invasion/brs_validation/coupling/table_across_state_by_score.tsv')
    v = rd('v3_invasion/brs_validation/coupling/table_alternative_score_validation.tsv')
    d = a.merge(v, left_on='label', right_on='score', how='left').drop(columns=['score'])
    return d.rename(columns={
        'label': 'score_or_axis', 'rho': 'across_state_spearman_rho', 'p': 'p_across_state',
        'genes_excluded': 'n_genes_excluded', 'genes_available': 'n_genes_available',
        'original_71_retained': 'n_of_71_score_genes_retained',
        'spearman_vs_published': 'spearman_rho_vs_published_score',
        'pearson_vs_published': 'pearson_r_vs_published_score',
        'auroc_BRAF_vs_RAS': 'AUROC_BRAF_vs_RAS_driver',
        'kappa_vs_published': 'cohens_kappa_vs_published_score',
        'adequate': 'meets_reconstruction_adequacy_criteria'})


def leading_reference_set(frame):
    """S6 subsection 2: name the leading reference set, which the brief asks to be stated.

    Taken from the `basis` string already in the table ("Gavish MP14 EMT-III: 15 of 50 programme
    genes shared with ..."), whose prefix is the set that led.  Where no set reached the coverage
    requirement the programme keeps a descriptive label, which is recorded as such.
    """
    d = frame.copy()
    basis = d['basis'].astype(str) if 'basis' in d.columns else pd.Series('', index=d.index)
    lead = basis.str.split(':').str[0].str.strip()
    lead = lead.where(~basis.str.startswith('no published set'),
                      'none reached the coverage requirement')
    d.insert(1, 'leading_reference_set', lead)
    return d


def matched_null_summary():
    """S10f: the two anonymous one-column `rho` vectors, summarised and named.

    Block 1 was results/v4_power/null_expression_matched_primary.tsv and block 2
    null_coexpression_matched_primary.tsv: 300 draws each of the across-state statistic under
    matched random signatures (scripts/external_validation/replication_power_and_null.py, N_NULL = 300).  Neither is a
    gene-overlap or alternative-axis control, which is what the old heading claimed.

    The summary of exactly those draws already exists as v4_power/table_null_primary.tsv and is
    used as written, rather than recomputed.  That matters: the coupling run in
    v3_invasion/brs_validation/coupling/ carries a different 200-draw null against a different
    observed value, and the two must not be mixed.  `percentile_of_observed` is the empirical
    lower-tail fraction in per cent, so it is restated as a fraction and no probability is
    reported as zero.
    """
    d = rd('v4_power/table_null_primary.tsv').copy()
    d['n_replicates'] = d.n_replicates.astype(int)
    d['lower_tail_fraction'] = (d.percentile_of_observed / 100).round(5)
    d['null'] = d['null'].map({
        'expression_matched': 'expression-matched random signatures',
        'coexpression_matched': 'co-expression-matched random signatures'})
    return d.rename(columns={
        'null': 'matched_null', 'n_replicates': 'n_random_signature_sets',
        'mean': 'null_mean', 'sd': 'null_sd',
        'q025': 'null_CI_lower95', 'q975': 'null_CI_upper95',
        'observed': 'observed_across_state_rho',
        'percentile_of_observed': 'percentile_of_observed_in_null',
        'mean_signature_coherence': 'mean_gene_coexpression_in_null_sets',
        'real_signature_coherence': 'mean_gene_coexpression_in_real_signatures'})[[
            'matched_null', 'n_random_signature_sets', 'observed_across_state_rho', 'null_mean',
            'null_sd', 'null_CI_lower95', 'null_CI_upper95', 'percentile_of_observed_in_null',
            'lower_tail_fraction', 'mean_gene_coexpression_in_null_sets',
            'mean_gene_coexpression_in_real_signatures']]


def fix_patient_dominance(frame):
    """S13 block 4: recompute `n_patients` and `patient_gini` over contributing patients.

    scripts/bulk_association/pseudobulk_signature_sensitivity.py:145-150 calls `value_counts()` on a categorical `patient`
    column, which returns a count for every one of the 81 patient categories, zeros included.  So
    `n_patients` was 81 for every state regardless of how many patients contribute, and
    `patient_gini` was computed across those zeros, overstating concentration (B_1: 0.8517 against
    0.7444).  `top_patient_share` and `top_dataset_share` are unaffected and are left as they are.
    """
    c = pd.read_parquet(f'{RES}/v3_figures/data/cells.parquet',
                        columns=['patient', 'dataset', 'state', 'treated', 'tissue'])
    c = c[(~c.treated.astype(bool)) & (c.tissue == 'primary') & c.state.notna()]
    c['state'] = c.state.astype(str)
    c['patient'] = c.patient.astype(str)

    def gini(x):
        x = np.sort(np.asarray(x, float))
        n = len(x)
        if n == 0 or x.sum() == 0:
            return np.nan
        return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))

    sid = frame.state.astype(str).str.split(' ').str[0]
    fixed = {}
    for s in sid.unique():
        pc = c.loc[c.state == s, 'patient'].value_counts()
        pc = pc[pc > 0]
        fixed[s] = (int(len(pc)), round(gini(pc.values), 6) if len(pc) else np.nan)
    d = frame.copy()
    d['n_patients'] = [fixed[s][0] for s in sid]
    d['patient_gini'] = [fixed[s][1] for s in sid]
    return d


def fix_dominance_vs_disagreement(frame):
    """S13 block 5: recompute the two `patient_gini` rows against the corrected metric.

    The disagreement per state is |logOR_base(cell-level) - logOR_base(patient-level pseudobulk)|,
    taken from block 1 of this same table, so nothing upstream is rerun.  Only the two rows whose
    `concentration_metric` is `patient_gini` change; the other six are untouched.
    """
    from supplementary_tables import editorial_pass as P  # the already-read workbook, for block 1
    blocks = P.read_workbook(P.SRC)['Table S13'][1]
    b1 = blocks[0][1].copy()
    for col in ('logOR_base',):
        b1[col] = pd.to_numeric(b1[col], errors='coerce')
    dom = fix_patient_dominance(blocks[3][1].copy())
    dom['sid'] = dom.state.astype(str).str.split(' ').str[0]
    g = dom.set_index('sid').patient_gini.astype(float)

    d = frame.copy()
    for c in ('spearman_with_disagreement', 'p'):
        d[c] = pd.to_numeric(d[c], errors='coerce')
    for ep in d.endpoint.unique():
        sub = b1[b1.endpoint == ep]
        a = sub[sub.marker_definition.str.contains('cell-level', na=False)]
        b = sub[sub.marker_definition.str.contains('pseudobulk', na=False)]
        a = a.set_index(a.state.astype(str).str.split(' ').str[0]).logOR_base
        b = b.set_index(b.state.astype(str).str.split(' ').str[0]).logOR_base
        both = a.index.intersection(b.index).intersection(g.index)
        disc = (a[both] - b[both]).abs()
        r = stats.spearmanr(g[both], disc, nan_policy='omit')
        m = (d.endpoint == ep) & (d.concentration_metric == 'patient_gini')
        d.loc[m, 'spearman_with_disagreement'] = round(float(r[0]), 6)
        d.loc[m, 'p'] = round(float(r[1]), 6)
        d.loc[m, 'n_states'] = len(both)
    return d


def fix_perfect_correlation_p(frame):
    """S12b block 2: a Spearman of exactly 1.0 at n = 6 printed P = 0.

    scipy's t-approximation is t = r*sqrt((n-2)/(1-r^2)), which divides by zero at r = 1, so the
    zero is an artefact rather than a probability.  The exact two-sided permutation probability for
    a perfect monotone relationship at n = 6 is 2/6! = 0.002778.
    """
    d = frame.copy()
    rho = pd.to_numeric(d.spearman_BRS_vs_TDS, errors='coerce')
    n = pd.to_numeric(d.n, errors='coerce')
    p = pd.to_numeric(d.p, errors='coerce')
    bad = (p == 0) & (rho.abs() == 1.0) & n.notna()
    for i in d.index[bad]:
        exact = 2.0 / float(math.factorial(int(n[i]))) if int(n[i]) <= 10 else np.nan
        d.loc[i, 'p'] = round(exact, 6)
    return d


_MP = {}


def _mp_labels():
    """{MP id: published label} from the state annotation written by malignant_state_names.py.

    The review table's current_label_in_figures column predates the curator's 26 December 2026
    naming decision, so it still carries the pre-review labels - two gene-triple placeholders and
    two names taken from the leading enrichment hit, which the naming rule forbids. The approved
    labels live in MP_LABEL in malignant_state_names and are persisted to state_annotation.json; that file is read
    here so the table cannot disagree with the figures.
    """
    if not _MP:
        d = json.load(open(f'{RES}/v5_states/state_annotation.json'))
        _MP.update({k: v['label'] for k, v in d['meta_programmes'].items()})
    return _MP


def populate_s6_published_label(frame):
    """Replace the stale label column with the approved published label."""
    lab = _mp_labels()
    d = frame.copy()
    col = 'current_label_in_figures' if 'current_label_in_figures' in d.columns else 'published_label'
    key = d.columns[0]
    missing = sorted({str(x) for x in d[key] if str(x) != 'nan'} - set(lab))
    assert not missing, f'no approved label for {missing}'
    d[col] = [lab.get(str(x), y) for x, y in zip(d[key], d[col])]
    return d


_LABELS = {}


def _published_labels():
    """{state_id: published label} for all 103 states, from Table S5a of this stage's own input.

    Not the tsv mirror of Table S5a and not table_state_display_names.tsv: this stage WRITES that
    mirror, so reading it would make a second run see its own output, and the display-names table
    covers the microenvironmental states only, not the sixteen malignant ones.  The pre-editorial
    workbook is the pristine input source_data_workbook always reads and never writes, so it is stable across
    runs and complete.
    """
    if not _LABELS:
        d = pd.read_excel(f'{RES}/v3_figures/supp_tables/backup/'
                          'Supplementary_Tables_preeditorial.xlsx', 'Table S5a', header=None)
        hdr = next(i for i in range(len(d)) if str(d.iat[i, 0]) == 'state_id')
        cols = [str(c) for c in d.iloc[hdr]]
        body = d.iloc[hdr + 1:]
        sid, dn = cols.index('state_id'), cols.index('display_name')
        _LABELS.update({str(a): str(b) for a, b in zip(body.iloc[:, sid], body.iloc[:, dn])
                        if str(a) != 'nan'})
    return _LABELS


def split_state_labels(frame, col='signature'):
    """Replace a 'Malignant_1 (ARMCX3/CLIC3/TG)' column with state_id + the published label.

    The marker-triple strings are the historical names the pipeline carried before the states were
    given their final labels, and the editorial rule is that a reader-facing table names a state by
    its permanent identifier and its published label, as Supplementary Table S5a does.  The label
    is read from the state catalogue rather than restated here, so the two cannot disagree.
    """
    lab = _published_labels()
    d = frame.copy()
    ids = d[col].astype(str).str.replace(r'\s*\(.*', '', regex=True)
    missing = sorted({i for i in ids if i not in lab})
    assert not missing, f'states absent from the S5a catalogue: {missing}'
    at = d.columns.get_loc(col)
    d = d.drop(columns=[col])
    d.insert(at, 'state_id', ids.values)
    d.insert(at + 1, 'state_label', [lab[i] for i in ids])
    return d


def state_assignment_block(frame):
    """S8b block 2: the final population and the two lines of evidence behind it, nothing else.

    The block arrives as the automated procedure's full working: for each state, its score for the
    assigned population AND for the best alternative AND their difference, the same three for the
    profile correlation, separate positive and negative z-scores, the detection maximum, the
    exclusion-rule flag, and the population's marker list and literature reference repeated on
    every row. That is an audit trail. A reader needs the state, what it was called, what the
    markers say, what the profile says, and a note where those disagreed.

    The final population is the frozen mapping, read from the hierarchy table rather than from the
    procedure's own column: manual review moved four states after the procedure ran, so the two
    differ at Myeloid_5, Myeloid_7, Myeloid_10 and Myeloid_21, and it is the frozen mapping that
    the paper uses. Where they differ the annotation note says so, since that is exactly the
    discordance a reader should see.
    """
    pop = pd.read_csv(f'{RES}/v5_states/table_population_hierarchy.tsv', sep='\t')
    final = dict(zip(pop.state, pop.population))
    d = frame.copy()
    auto = d['assigned_population'] if 'assigned_population' in d else d.iloc[:, 3]
    note = d['verdict'].astype(str).map(lambda v: VERDICT.get(v, v)) if 'verdict' in d else ''
    fin = [final.get(s, 'not aggregated into a population') for s in d['state']]
    moved = [f' (moved on review from {a})' if final.get(s) and a != final.get(s) else ''
             for s, a in zip(d['state'], auto)]
    out = pd.DataFrame({
        'state_id': d['state'],
        'compartment': d['compartment'],
        'final_population': fin,
        'marker_supported_population': d['marker_best_population'],
        'marker_score_for_final_population': d['marker_score_assigned'],
        'profile_supported_population': d['profile_best_population'],
        'profile_r_for_final_population': d['profile_r_assigned'],
        'annotation_note': [n + m for n, m in zip(note, moved)]})
    return out


def fna_signature_discrimination():
    """S12c: the per-signature discrimination Fig. 7c plots, which no worksheet carried.

    results/v4_fna/table_malignant_state_auroc.tsv, from fna_measurability.py: each of the 16
    malignant state signatures scored in the 14 aspirates with confirmed lesion sampling (eight
    cancers, six benign nodules).  Fig. 7c's legend sends the reader to these exact permutation
    probabilities, and they were in no table.  Every P value is an integer multiple of 1/3003, so
    the test enumerates all C(14, 8) = 3,003 splits rather than sampling them; the smallest
    attainable two-sided value is 2/3003 = 0.000666, which is what the two signatures at AUROC 1.00
    take.  Added as a subsection of the table that already holds the composite scores for the same
    comparison, not as a worksheet of its own.
    """
    d = rd('v4_fna/table_malignant_state_auroc.tsv').copy()
    d['retained'] = d.retained.astype(bool)
    d = d.sort_values('AUROC_sampled_vs_benign', ascending=False).reset_index(drop=True)
    d = d.rename(columns={'AUROC_sampled_vs_benign': 'AUROC_malignant_vs_benign',
                          'n_genes': 'n_signature_genes',
                          'retained': 'meets_measurability_criteria',
                          'p': 'p_exact_permutation'})
    return split_state_labels(d)


# ------------------------------------------------------------------ S7a retention outcomes
def populate_s7a_retention(frame):
    """Fill the retention outcome for all 125 candidate states, not just the six already filled.

    The table promises 'the final retention, exclusion or reassignment outcome for 125 candidate
    states', but 119 rows were blank. The outcome is not re-decided here: it is read off the
    records that already exist.

      retain     - the state is in the final 103-state catalogue (Table S5a). 102 candidates are.
      relineage  - B_15, already recorded, moved to the myeloid compartment as Myeloid_29, which
                   is the 103rd state and has no candidate row of its own.
      exclude    - the state is absent from the final catalogue. Five already carried a reason.
                   The remaining 17 are filled from the retention criteria in derive_cell_states.py:
                     * 16 fail the gene-complexity criterion, median gene count below 0.6x the
                       compartment median. Their measured ratio is quoted per state, so the reason
                       is the measurement, not the tier word it produced.
                     * Malignant_ATC_0 fails only cross-dataset replication, and fails it for a
                       structural reason: the anaplastic compartment draws on a single dataset, so
                       there was no second dataset to replicate in. It is named here rather than
                       derived, because the count that explains it (datasets_tested = 0) is not a
                       column of this table.

    Judgement recorded: no blank row is called 'retain' because it is blank. Membership of the
    final catalogue decides it, and every exclusion names the criterion it failed. The tier words
    'low-quality' and 'not robust' are deliberately not used as outcomes: they are the internal
    labels those criteria produce, and would read as findings about the cells.
    """
    d = frame.copy()
    final = set(_published_labels())
    status, reason = [], []
    for r in d.itertuples():
        sid = str(r.state_id)
        prior = '' if pd.isna(r.curation_action) else str(r.curation_action)
        why = '' if pd.isna(r.curation_reason) else str(r.curation_reason)
        # The numerical reasons stand on their own; the tier word in front of them does not.
        why = re.sub(r'^low-quality:\s*', '', why)
        if sid in final:
            assert not prior, f'{sid} is in the final catalogue but carries status {prior!r}'
            status.append('retain'); reason.append('')
        elif prior:
            status.append(prior); reason.append(why)
        else:
            g = float(r.genes_relative)
            if g < 0.6:
                status.append('exclude')
                reason.append(f'median gene count {g:.2f}x the compartment median, below the '
                              f'0.6x gene-complexity threshold for retention')
            elif sid == 'Malignant_ATC_0':
                status.append('exclude')
                reason.append('not replicated across datasets: the anaplastic compartment draws '
                              'on a single dataset, so cross-dataset replication could not be '
                              'tested')
            else:
                raise AssertionError(f'{sid} is absent from the final catalogue and matches no '
                                     f'recorded exclusion criterion (genes_relative {g:.2f})')
    d['curation_action'] = status
    d['curation_reason'] = reason
    n = pd.Series(status).value_counts()
    assert n.get('retain', 0) + n.get('exclude', 0) + n.get('relineage', 0) == len(d)
    assert n.get('retain', 0) == 102, f'expected 102 retained candidates, got {n.get("retain", 0)}'
    return d

# ------------------------------------------------------------------ S8a reference gene sets
# The publication-facing provenance of each reference gene set: the citation, the published
# membership, what was changed here, how it is scored, and whether it is scored in the reported
# analyses. The development history - when a set was renamed, which figure panel was dropped with
# it, which script built it, the checksum of the local source file - is deliberately not here. It
# is kept in results/v5_provenance/table_gene_set_provenance.tsv and in the pre-editorial workbook
# under backup/, which this stage reads and never writes.
#
# Judgement recorded: 'scored_in_reported_analyses' is No for eight sets, for two distinct reasons
# that are kept apart rather than merged into one word. Four sets (Dedifferentiation-like,
# Metallothioneins, KRT19/FN1 invasive epithelium, MHC-II antigen presentation) were withdrawn on
# provenance grounds - no publication defines the list under that name. Four (SPP1+ TAM, M2-like /
# CCL18 TAM, myCAF, iCAF) were either never selected by the compartment-restriction filter or were
# withdrawn because the name misdescribes the genes. Both are stated per set.
_GS_SOURCE = {
    'MSigDB Hallmark collection (50 sets)':
        'Enrichr library "MSigDB_Hallmark_2020", a re-export of the MSigDB hallmark collection of '
        'Liberzon et al., Cell Syst 1:417-425 (2015)',
    'Partial EMT (Puram 2017)':
        'Puram et al., Cell 171:1611-1624.e24 (2017), doi:10.1016/j.cell.2017.10.044, Table S7, '
        'p-EMT column, top 30',
    'Thyroxine biosynthesis (Reactome)':
        'Reactome pathway R-HSA-209968 "Thyroxine biosynthesis", Homo sapiens, database version '
        '99; the set is every distinct UniProt-backed gene name among the pathway participants',
    'Dedifferentiation-like (Pu 2021)':
        'Pu et al., Nat Commun 12:6058 (2021), doi:10.1038/s41467-021-26343-3. The paper defines '
        'no dedifferentiation gene set; genes were taken from three separate statements in the text',
    'Metallothioneins (LN, Pu 2021)':
        'Pu et al., Nat Commun 12:6058 (2021), doi:10.1038/s41467-021-26343-3. The paper defines '
        'no metallothionein gene set; four genes are named in one sentence',
    'KRT19/FN1 invasive epithelium':
        'No single publication; assembled for this study from canonical papillary-carcinoma '
        'epithelial and invasive markers, and named for the two genes that lead it',
    'T-cell exhaustion':
        'No single publication; assembled for this study from canonical exhaustion checkpoints and '
        'markers (co-inhibitory receptors plus TOX, ENTPD1, LAYN, CXCL13). Consistent with the '
        'pan-cancer T-cell literature but matching no published list',
    'Cytotoxicity':
        'No single publication; assembled for this study from canonical granzyme, perforin and '
        'granulysin cytotoxic effector markers',
    'MHC-II antigen presentation':
        'No single publication; assembled for this study from the classical HLA class II genes '
        'plus CD74 and the transactivator CIITA',
    'SPP1+ TAM':
        'No single publication; assembled for this study from canonical markers of the '
        'SPP1+/TREM2+ lipid-associated macrophage programme',
    'M2-like / CCL18 TAM':
        'No single publication; assembled for this study from canonical markers of the '
        'CCL18+/FOLR2+ tissue-resident-like macrophage programme',
    'myCAF':
        'No single publication; assembled for this study from canonical myofibroblastic CAF '
        'markers (contractile and matrix genes), after the myCAF/iCAF distinction of Elyada et '
        'al., Cancer Discov 9:1102-1123 (2019), which does not publish this gene list',
    'iCAF':
        'No single publication; assembled for this study and named for the inflammatory CAF of the '
        'same myCAF/iCAF distinction, which does not publish a gene list',
    'Matrix remodelling':
        'No single publication; assembled for this study from canonical fibrillar collagen, '
        'proteoglycan and matrix-protease genes',
    'Tip-cell angiogenesis':
        'No single publication; assembled for this study from canonical endothelial tip-cell '
        'markers, including the established tip-cell genes ESM1, APLN, ANGPT2 and PGF',
}

_GS_DEV = {
    'T cell-inflamed GEP (Ayers 2017)':
        'Membership is exact. Two other sets in the same paper should not be confused with it: the '
        '6-gene IFN-gamma signature (IDO1, CXCL10, CXCL9, HLA-DRA, STAT1, IFNG) and the 18-gene '
        'expanded immune gene signature, both in Table 2. The published GEP is a weighted score, '
        'with weighting determined by regression coefficients, on housekeeping-normalised '
        'NanoString data; here it is an unweighted mean of z-scores. The compartment-restricted '
        'implementation scored in the fine-grained analyses holds 6 of these 18 genes (CCL5, CD8A, '
        'CXCR6, LAG3, NKG7, TIGIT) and is named "T/NK-restricted: T cell-inflamed GEP (Ayers 2017) '
        '[6 of 18 genes]" so that it cannot be read as the published set.',
    'Thyroxine biosynthesis (Reactome)':
        'None in membership: the set is the pathway as Reactome defines it. 13 of the 14 genes are '
        'measured in the single-cell atlas; TSHB, a pituitary subunit, is absent. Six genes overlap '
        'the thyroid differentiation score, so the two columns of Fig. 2f are related but not '
        'independent.',
    'Dedifferentiation-like (Pu 2021)':
        'Only 3 of the 6 genes carry the dedifferentiation label in the source. S100A4 and HSPB1 '
        'are named by the paper as cell-cycle genes upregulated in post-RAI subcutaneous '
        'metastases, a different comparison; TMSB4X is named as a gene upregulated in malignant '
        'versus non-malignant thyrocytes. The set is therefore a composite assembled here, not a '
        'signature reported by Pu et al., and should be cited as such.',
    'Metallothioneins (LN, Pu 2021)':
        'Two genes were added beyond the four the paper names: MT1F, which the paper mentions only '
        'in a separate list of genes correlated with the thyroid differentiation score, and MT1M, '
        'which does not appear in the paper at all. The set is a metallothionein-family panel, not '
        'a Pu et al. signature.',
}

_GS_NOT_SCORED = {
    'Dedifferentiation-like (Pu 2021)':
        'Withdrawn: no publication defines this list; it is a composite assembled here from three '
        'separate statements in Pu et al.',
    'Metallothioneins (LN, Pu 2021)':
        'Withdrawn: no publication defines this list; two of its six genes are not named as '
        'metallothionein-programme genes by the source.',
    'KRT19/FN1 invasive epithelium':
        'Withdrawn: no published signature describes this combined epithelial-and-invasive '
        'construct, and the nearest published epithelial programmes (the epithelial-differentiation '
        'meta-signatures of Puram et al., Table S7) are squamous and so do not apply to thyroid '
        'follicular epithelium.',
    'MHC-II antigen presentation':
        'Withdrawn: no publication defines this list. Interferon-gamma response (hallmark) and '
        'Gavish MP18 Interferon/MHC-II cover the same biology.',
    'SPP1+ TAM':
        'Not selected by the compartment-restriction filter. The atlas population of the same name '
        'is unaffected: it is named from its own marker genes, not from this list.',
    'myCAF':
        'Not selected by the compartment-restriction filter.',
    'M2-like / CCL18 TAM':
        'Withdrawn: "M2-like" invokes the M1/M2 polarisation scheme, which these genes do not '
        'implement - they are resident FOLR2+ macrophage markers - so the name misdescribes the '
        'list. The hallmark inflammatory, complement and interferon-gamma sets cover myeloid '
        'signalling in that compartment.',
    'iCAF':
        'Withdrawn: these genes (PI16, DPT, CCDC80, CFD, C7) are closer to universal/adventitial '
        'fibroblast markers than to the IL6/CXCL1 iCAF phenotype, so the name misdescribes the '
        'list. Matrix remodelling and the hallmark TGF-beta and EMT sets remain for that '
        'compartment.',
}

_GS_STUDY_DEFINED_DEV = ('Not a published signature. It should be read as a marker panel named for '
                         'the programme it is meant to track, and carries no claim of equivalence '
                         'to any published set.')


def clean_reference_gene_sets(frame):
    """S8a block 2: publication-facing provenance, with the development history left upstream."""
    d = frame.copy()
    names = set(d.gene_set)
    unknown = sorted(set(_GS_SOURCE) | set(_GS_DEV) | set(_GS_NOT_SCORED) - names)
    assert not (set(_GS_SOURCE) - names), f'source rewrite for absent sets: {sorted(set(_GS_SOURCE) - names)}'
    assert not (set(_GS_DEV) - names), f'deviation rewrite for absent sets: {sorted(set(_GS_DEV) - names)}'
    assert not (set(_GS_NOT_SCORED) - names), f'status for absent sets: {sorted(set(_GS_NOT_SCORED) - names)}'
    d['source'] = [_GS_SOURCE.get(g, s) for g, s in zip(d.gene_set, d.source)]
    dev = []
    for g, v, cls in zip(d.gene_set, d.deviations_from_published, d.provenance_class):
        if g in _GS_DEV:
            dev.append(_GS_DEV[g])
        elif cls == 'ad hoc':
            dev.append(_GS_STUDY_DEFINED_DEV)
        else:
            dev.append(v)
    d['deviations_from_published'] = dev
    at = d.columns.get_loc('scoring_method') + 1
    d.insert(at, 'scored_in_reported_analyses',
             ['No' if g in _GS_NOT_SCORED else 'Yes' for g in d.gene_set])
    d.insert(at + 1, 'reason_not_scored', [_GS_NOT_SCORED.get(g, '') for g in d.gene_set])
    return d


def tidy_malignant_concordance(frame):
    """S7b block 2: two columns each packed several statistics into one sentence.

    `differentiation_rank` carried a score, a rank and an FDR for two reference programmes;
    `concordance_published_programmes` carried a correlation, a gene overlap and an FDR for three
    different "best" hits.  Both are rebuilt as numeric columns from
    table_malignant_name_evidence.tsv, the table those sentences were formatted from in
    malignant_name_evidence.py:311-319, rather than parsed back out of the text.

    The reference collection behind `published_set_best` is not only Gavish's meta-programmes: it
    includes the MSigDB hallmark and other reference sets, so the hallmark hits that win for some
    states (Malignant_18, for one) are reported under their own column name.  Overlap with a
    published programme is concordance, not independent functional validation.
    """
    E = pd.read_csv(f'{RES}/v3_figures/superseded/malignant_families_2026-12-26/'
                    'table_malignant_name_evidence.tsv', sep='\t').set_index('state')
    d = frame.copy()
    g = E.reindex(d.state_id.astype(str).values)
    assert g.gavish_r.notna().all(), 'a state in S7b block 2 is absent from the evidence table'
    out = {
        'thyroid_differentiation_score': g.tds_score.round(3).values,
        'thyroid_differentiation_rank_of_16': g.tds_rank.astype(int).values,
        'thyroid_differentiation_BH_FDR': g.tds_FDR.values,
        'thyroxine_biosynthesis_score': g.thyroxine_score.round(3).values,
        'thyroxine_biosynthesis_rank_of_16': g.thyroxine_rank.astype(int).values,
        'thyroxine_biosynthesis_BH_FDR': g.thyroxine_FDR.values,
        'best_correlated_published_metaprogramme': g.gavish_best_by_correlation.values,
        'pearson_r_with_best_correlated_metaprogramme': g.gavish_r.round(3).values,
        'best_overlapping_published_metaprogramme': g.gavish_best_by_overlap.values,
        'shared_genes_with_best_overlapping_metaprogramme_of_25':
            g.gavish_shared_genes.astype(int).values,
        'best_overlapping_reference_gene_set': g.published_set_best.values,
        'shared_genes_with_best_reference_gene_set_of_25':
            g.published_set_shared.astype(int).values,
        'BH_FDR_for_best_reference_gene_set_overlap': g.published_set_FDR.values,
    }
    at = d.columns.get_loc('differentiation_rank')
    d = d.drop(columns=['differentiation_rank', 'concordance_published_programmes'])
    for j, (k, v) in enumerate(out.items()):
        d.insert(at + j, k, v)
    return d


# ================================================================================= the table edits
CI = {'lo': 'OR_CI_lower95', 'hi': 'OR_CI_upper95'}

# The population-audit vocabulary, restated as the test outcome each term stands for.  The wording
# follows the decision rules set out in scripts/state_annotation/population_assignment_audit.py:41-49 exactly: these are
# the two tests' outcomes, not a judgement about the biology.
VERDICT = {
    'CONFIRMED':
        'marker score highest for the assigned population',
    'CONFIRMED (weak detection)':
        'marker score highest for the assigned population, detection below the requirement',
    'SUPPORTED BY PROFILE':
        'profile names the assigned population, markers favour another',
    'STATE-DEFINED':
        'programme-defined population, lineage test not applicable',
    'STATE-DEFINED (weak)':
        'programme-defined population, lineage test not applicable, detection below the requirement',
    'UNRESOLVED':
        'neither test favours the assigned population, and the two disagree',
    'UNRESOLVED (profile undefined: assigned population has one state)':
        'neither test favours the assigned population; profile undefined, one state in population',
    'UNRESOLVED (margin below requirement)':
        'neither test favours the assigned population; profile margin below the requirement',
    'UNRESOLVED (profile preference within noise)':
        'neither test favours the assigned population; profile preference within noise',
    'REASSIGN':
        'both tests name the same alternative population; state reassigned',
}

EDITS = {

    # ------------------------------------------------------------------------------------- S1
    'Table S1': dict(
        title='Dataset identification and eligibility',
        caption='GSE148673 was identified as an external cohort member, then excluded: its five libraries '
                'duplicate five GSE193581 libraries already in the atlas (Table S14), so the external '
                'evaluation rests on five datasets in four study sources.',
        why='heading and caption describe the data rather than enumerate the blocks',
        blocks={
            0: dict(heading='Search queries'),
            1: dict(heading='Eligibility criteria'),
            2: dict(heading='Dataset screening',
                    rename={'note': 'screening_reason_or_note'}),
        }),

    # ------------------------------------------------------------------------------------- S2
    'Table S2': dict(
        title='Sample annotation, quality control and cellular composition',
        caption='116 samples from 78 individually identifiable patients and three pooled libraries, which are '
                'excluded from patient-level analyses. Blank clinical fields are unavailable annotation. Filter '
                'categories overlap, so a cell may fail more than one. Fractions are of final annotated cells.',
        blocks={
            0: dict(rename={
                'median_DecontX_contamination': 'median_DecontX_contamination_fraction',
                'pct_cells_contamination_above_0.3':
                    'pct_cells_with_DecontX_contamination_above_0.3'}),
        }),

    # ------------------------------------------------------------------------------------- S3
    'Table S3': dict(
        title='Major cellular compartment assignments',
        caption='Leiden clusters at resolution 2.0. CellTypist annotations (Immune_All_Low, majority voting) '
                'are given for immune clusters only.',
        blocks={
            0: dict(rename={'runner_up_compartment': 'second_ranked_compartment',
                            'low_confidence_flag': 'assignment_status'},
                    values={'low_confidence_flag': {'True': 'assigned, low score margin',
                                                    'False': 'assigned'}},
                    why='a flag is replaced by the assignment outcome it stands for; no mixed or '
                        'uncertain cluster is turned into a confidently assigned one'),
        }),

    # ------------------------------------------------------------------------------------- S4a
    'Table S4a': dict(
        title='Inferred malignant-cell assignment and sensitivity to state exclusion',
        caption='Copy-number evidence and paratumour contamination are inferred from expression, not measured. '
                'Complexity threshold 1,648 detected genes, the 0.6x compartment median. The expression index '
                'is the 15-gene papillary panel minus the 16-gene differentiation panel (Methods); the genes '
                'dropped from each signature to test its influence are in Table S4b.',
        why='four subsection titles named content the table does not hold',
        blocks={
            0: dict(heading='Inferred copy-number evidence by patient',
                    rename={'note': 'analysis_status_or_reason'}),
            1: dict(heading='Malignant-cell assignment criteria by dataset and tissue'),
            2: dict(heading='Paratumour thyrocytes exceeding malignant-assignment thresholds',
                    why='these cells are not independently shown to be non-malignant, so this is '
                        'not a false-positive rate'),
            3: dict(heading='Paratumour samples flagged for possible tumour contamination',
                    rename={'tumour_contaminated': 'putative_tumour_contamination_flag'}),
            4: dict(heading='Distribution of CNV-supported cells by dataset',
                    rename={'cnv_cells': 'n_CNV_supported_cells', 'patients': 'n_patients',
                            'samples': 'n_samples',
                            'cnv_cells_in_retained_states':
                                'n_CNV_supported_cells_in_retained_states'},
                    why='no caller or reference is listed in these columns'),
            5: dict(heading='Patient-specific CNV reference sizes and correlation thresholds',
                    rename={'n_ref': 'n_reference_cells',
                            'corr_thr': 'correlation_threshold'},
                    why='not ATC clone matching, which is in the first subsection'),
            6: dict(heading='Transcriptional complexity and retention of candidate malignant '
                            'states',
                    drop=['low_quality', 'tier', 'robust_state', 'dominated',
                          'complexity_threshold'],
                    drop_why={
                        'low_quality': 'unexplained quality label; lower complexity is the stated '
                                       'exclusion criterion, not evidence of a technical artefact',
                        'tier': 'internal selection tier, superseded by retained',
                        'robust_state': 'adds nothing beyond replicated',
                        'dominated': 'patient and dataset concentration is in Table S7a',
                        'complexity_threshold': 'constant; moved to the caption and Methods'},
                    rename={'fails_complexity': 'below_complexity_threshold',
                            'median_contam': 'median_DecontX_contamination_fraction',
                            'median_ribo': 'median_ribosomal_fraction',
                            'cnv_positive_pct': 'pct_CNV_supported_cells'},
                    why='all 20 candidate states and all four excluded states are retained'),
            7: dict(heading='Nodal associations of excluded malignant-state signatures',
                    rename={'discarded_label': 'excluded_state_id',
                            'lo_base': 'OR_CI_lower95_base', 'hi_base': 'OR_CI_upper95_base',
                            'lo_adj': 'OR_CI_lower95_adj', 'hi_adj': 'OR_CI_upper95_adj'},
                    why='negative and sign-reversing results are retained; this is not a gene panel'),
        }),

    # ------------------------------------------------------------------------------------- S4b
    'Table S4b': dict(
        title='Sensitivity of malignant-state signatures to malignant-cell assignment',
        caption='Recovery required AUROC >= 0.80 against an independently defined cluster of at least 20 cells. '
                'Odds ratios are from the base model of Table S9a, on the all-comers nodal endpoint and on '
                'extrathyroidal extension. Copy-number support is inferred from expression.',
        blocks={
            0: dict(drop=['state_name'],
                    drop_why={'state_name': 'historical marker-triple label; the permanent state '
                                            'ID and the final published label are both retained'},
                    rename={'cells': 'n_cells',
                            'cnv_confirmed': 'n_CNV_supported_cells',
                            'cnv_share': 'fraction_CNV_supported',
                            'cnv_share_primary': 'fraction_CNV_supported_primary',
                            'patients_ge20_cnv_cells': 'n_patients_ge20_CNV_supported_cells',
                            'CNV_only_best_AUROC': 'best_AUROC_in_CNV_supported_cells',
                            'CNV_only_recovered': 'recovered_in_CNV_supported_cells',
                            'CNV_only_cells_in_state': 'n_CNV_supported_cells_in_state',
                            'recovered_in_nonmalignant_best_AUROC':
                                'best_AUROC_in_nonmalignant_clusters',
                            'also_present_in_nonmalignant':
                                'recovered_in_nonmalignant_clusters',
                            'removed': 'excluded_assignment_genes'},
                    why='inferred copy-number evidence is called CNV-supported, not CNV-confirmed'),
        }),

    # ------------------------------------------------------------------------------------- S5a
    'Table S5a': dict(
        title='Catalogue of the 103 retained cellular states',
        caption='Recurrence counts patients and datasets contributing at least 20 cells. Held-out recovery '
                'required AUROC >= 0.80 against the best-matched held-out cluster. Markers are Wilcoxon markers '
                'against the rest of the compartment (BH-adjusted P < 0.01, log fold change > 0.5, detected in '
                'at least 20% of cells) and are the state signature. External evaluation used five datasets '
                'from four independent sources after deduplication (Table S5b).',
        why='the caption no longer implies six independent external datasets',
        blocks={
            0: dict(drop=['state_name', 'flag', 'curation'],
                    drop_why={
                        'state_name': 'historical marker-triple label, redundant with state_id and '
                                      'display_name',
                        'flag': 'the long-transcript metric itself is in Table S7a',
                        'curation': 'retention and reassignment outcomes are in Table S7a'},
                    rename={'display_name': 'state_label',
                            'heldout_AUROC': 'heldout_best_AUROC',
                            'median_umi': 'median_UMI',
                            'external_replicated': 'external_recovered',
                            'external_sources_replicated': 'external_sources_recovered',
                            'datasets_replicated': 'n_datasets_recovered',
                            'datasets_tested': 'n_datasets_tested'}),
        }),

    # ------------------------------------------------------------------------------------- S5b
    'Table S5b': dict(
        title='Recovery of cellular states in independent single-cell datasets',
        caption='Recovery required AUROC >= 0.80 in a cluster of at least 20 cells; specific recovery '
                'additionally required one-to-one matching and BH FDR < 0.05 against 1,000 matched signatures. '
                'Of the 103 states, 87 were recovered by AUROC, 53 passed one-to-one matching, 70 the matched '
                'null and 43 all three.',
        blocks={
            0: dict(heading='External cohort composition'),
            1: dict(heading='State recovery by source',
                    rename={'replicated': 'recovered', 'cells': 'n_cells',
                            'best_cluster_cells': 'n_cells_in_best_cluster'}),
            2: dict(heading='Specificity of state recovery',
                    drop=['state_name', 'matched_null_median', 'matched_null_p',
                          'matched_null_FDR'],
                    drop_why={
                        'state_name': 'historical marker-triple label, redundant with state',
                        'matched_null_median': 'the preliminary 50-set null of '
                                               'external_recovery_specificity.py, superseded by the '
                                               '1,000-set test that recovered_specific rests on',
                        'matched_null_p': 'as above',
                        'matched_null_FDR': 'as above'},
                    rename={'margin': 'AUROC_difference_best_second',
                            'best_cluster_cells': 'n_cells_in_best_cluster',
                            'best_AUROC_fast': 'observed_AUROC_for_matched_null',
                            'null1000_median': 'matched_null_median_1000_sets',
                            'null1000_p95': 'matched_null_p95_1000_sets',
                            'null1000_p': 'p_vs_matched_null_1000_sets',
                            'null1000_FDR': 'FDR_vs_matched_null_1000_sets',
                            'best_cluster_shared_with_other_recovered_state':
                                'best_cluster_shared_with_another_recovered_state'},
                    why='best_AUROC_fast is the observed AUROC against which the 1,000-set null was '
                        'evaluated (external_recovery_matched_null.py:60), distinct from best_AUROC, so '
                        'it is retained under its meaning'),
        }),

    # ------------------------------------------------------------------------------------- S6
    'Table S6': dict(
        title='Recurrent malignant-cell meta-programmes and reference gene-set overlap',
        caption='Per-sample non-negative matrix factorisation. Hypergeometric P values are BH-corrected across '
                'reference sets separately for each meta-programme. Non-recurrent candidates are included alongside the '
                'seven retained programmes. Labels describe transcriptional similarity and do not establish '
                'histological identity.',
        why='the caption no longer states that every row is one of the seven retained programmes',
        blocks={
            0: dict(heading='NMF meta-programmes and recurrence',
                    rename={'recurrent_ge3_patients_ge2_datasets': 'meets_recurrence_criterion',
                            'n_programmes': 'n_factors', 'datasets': 'contributing_datasets'}),
            1: dict(heading='Summary of reference gene-set overlap',
                    replace=leading_reference_set,
                    order=['meta_programme', 'leading_reference_set'],
                    drop=['name', 'short_name', 'naming_rule', 'basis', 'runner_up_set',
                          'top3_genes', 'n_programmes', 'n_patients', 'n_datasets'],
                    drop_why={
                        'name': 'automatically produced label, superseded by the final published '
                                'label',
                        'short_name': 'as above',
                        'naming_rule': 'code implementation detail',
                        'basis': 'free-text justification',
                        'runner_up_set': 'the full ranked test is in the next subsection',
                        'top3_genes': 'duplicated by genes_50 in the first subsection',
                        'n_programmes': 'duplicated from the first subsection',
                        'n_patients': 'duplicated from the first subsection',
                        'n_datasets': 'duplicated from the first subsection'},
                    rename={'coverage': 'coverage_of_leading_reference_set'}),
            2: dict(heading='Overlap with reference gene sets',
                    rename={'shared_genes': 'n_shared_genes',
                            'shared': 'shared_gene_symbols',
                            'p': 'p_hypergeometric'}),
            3: dict(heading='Sensitivity of reference-set annotation to test settings',
                    drop=['distribution', 'pct_descriptive'],
                    drop_why={'distribution': 'verbose internal string; the proportions are in the '
                                              'remaining columns',
                              'pct_descriptive': 'recoverable from the remaining fractions'},
                    rename={'published_name': 'reference_set_derived_label',
                            'modal_name': 'most_frequent_assigned_label',
                            'modal_share': 'fraction_of_settings_giving_modal_label',
                            'published_share':
                                'fraction_of_settings_giving_reference_set_derived_label',
                            'settings': 'n_settings_tested',
                            'distinct_names': 'n_distinct_labels_seen'},
                    why='these quantify the stability of the naming algorithm, not biological '
                        'validation of the final label'),
            4: dict(heading='Final published label for each meta-programme',
                    replace=populate_s6_published_label,
                    drop=['original_name', 'name_from_the_enrichment_test', 'top_20_genes',
                          'recurrence', 'pathway_enrichment_top6', 'naming_stability',
                          'biological_reading', 'literature_thyroid_specific',
                          'literature_pan_cancer', 'supported', 'speculative_or_caution',
                          'proposed_name', 'n_thyroid_identity_genes_of_50'],
                    drop_why={
                        'original_name': 'historical label',
                        'name_from_the_enrichment_test': 'the test output is in the overlap '
                                                         'subsection; no name is inherited from it',
                        'top_20_genes': 'duplicated by genes_50',
                        'recurrence': 'duplicated by the first subsection',
                        'pathway_enrichment_top6': 'duplicated by the overlap subsection',
                        'naming_stability': 'duplicated by the sensitivity subsection',
                        'biological_reading': 'free-text opinion',
                        'literature_thyroid_specific': 'free-text discussion',
                        'literature_pan_cancer': 'free-text discussion',
                        'supported': 'free-text opinion',
                        'speculative_or_caution': 'free-text opinion',
                        'proposed_name': 'candidate name not adopted',
                        'n_thyroid_identity_genes_of_50': 'exploratory tally, not from a defined '
                                                          'published gene set'},
                    rename={'current_label_in_figures': 'published_label',
                            'coverage_of_leading_set': 'coverage_of_leading_reference_set'},
                    why='the programme-by-programme review goes to backup; the final label and the '
                        'numeric match are kept'),
        }),

    # ------------------------------------------------------------------------------------- S7a
    'Table S7a': dict(
        title='Cellular state quality-control and retention criteria',
        caption='125 candidate states. Gene counts, ribosomal expression and doublet scores are relative to the '
                'compartment median; the criteria and their thresholds are in Methods. 102 retained, 22 '
                'excluded and one reassigned to another compartment; each exclusion names the criterion it '
                'failed.',
        blocks={
            0: dict(replace=populate_s7a_retention,
                    drop=['tier_before_curation', 'final_tier', 'audit_flags', 'state_name'],
                    drop_why={
                        'tier_before_curation': 'internal tier, superseded by retention_status',
                        'final_tier': 'internal tier, superseded by retention_status',
                        'audit_flags': 'free-text flags without the measurement behind them; the '
                                       'measurements are the retained quantitative columns',
                        'state_name': 'historical marker-triple label'},
                    rename={'curation_action': 'retention_status',
                            'curation_new_state': 'reassigned_state_id',
                            'curation_reason': 'exclusion_or_reassignment_reason',
                            'foreign_lineage': 'alternative_lineage',
                            'foreign_frac': 'fraction_expressing_alternative_lineage_markers',
                            'foreign_vs_peers':
                                'alternative_lineage_marker_enrichment_vs_peers',
                            'median_DecontX_contamination':
                                'median_DecontX_contamination_fraction'},
                    why='heuristic flags are replaced by the measured criterion and the decision '
                        'taken; no flag is treated as a proven cell identity'),
        }),

    # ------------------------------------------------------------------------------------- S7b
    'Table S7b': dict(
        title='Reference-programme scores and concordance of malignant transcriptional states',
        caption='Reference-programme scores in patient-level pseudobulk for the 16 retained malignant states, '
                'with BH-adjusted FDR across all 192 state-by-programme tests. Scores are mean-centred '
                'across the sixteen states. Concordance is reported as the correlation, the number of the 25 '
                'signature genes shared and the BH-adjusted FDR for that overlap. Overlap with a published '
                'programme is concordance, not independent functional validation; no state label is taken from '
                'its leading enrichment hit.',
        blocks={
            0: dict(heading='Reference-programme scores',
                    drop=['naming_evidence', 'state_identifier'],
                    drop_why={
                        'naming_evidence': 'repeats a historical naming narrative on every row, '
                                           'including withdrawn names',
                        'state_identifier': 'marker-triple string; state holds the permanent ID'},
                    rename={'biological_name': 'state_label',
                            'evidence_class': 'annotation_basis',
                            'mean_centred': 'mean_centred_score'}),
            1: dict(heading='Concordance with atlas-derived and published meta-programmes',
                    replace=tidy_malignant_concordance,
                    drop=['original_name', 'current_marker_based_name',
                          'reference_programme_scores', 'evidence_for_original_name',
                          'evidence_against_or_alternative', 'claim_type', 'proposed_name',
                          'literature_thyroid_specific', 'literature_pan_cancer'],
                    drop_why={
                        'original_name': 'historical label',
                        'current_marker_based_name': 'superseded by the final state label',
                        'reference_programme_scores': 'supplied in full by the first subsection',
                        'evidence_for_original_name': 'free-text justification',
                        'evidence_against_or_alternative': 'free-text justification',
                        'claim_type': 'internal classification of the claim',
                        'proposed_name': 'candidate name not adopted',
                        'literature_thyroid_specific': 'free-text discussion',
                        'literature_pan_cancer': 'free-text discussion'},
                    rename={'concordance_our_7_metaprogrammes':
                                'atlas_metaprogrammes_sharing_3_or_more_of_25_genes'},
                    why='the correlation, gene overlap and FDR packed into one sentence are '
                        'given as numeric columns, read from the table those sentences were '
                        'formatted from'),
        }),

    # ------------------------------------------------------------------------------------- S8a
    'Table S8a': dict(
        title='Gene signatures and reference gene-set provenance',
        caption='Of the 17 named reference sets, five are published lists used unchanged; the remainder are '
                'published lists modified here or assembled for this study, as the provenance column states. '
                'Ten of the eighteen sets are scored in the reported analyses; for the eight that are not, the '
                'reason is given per set.',
        blocks={
            0: dict(heading='Primary signature gene lists'),
            1: dict(heading='Alternative patient-level state signatures',
                    drop=['state_name'],
                    drop_why={'state_name': 'historical marker-triple label'},
                    rename={'new_markers': 'pseudobulk_marker_genes',
                            'overlap_with_original': 'n_shared_markers',
                            'original_markers_with_patient_support':
                                'n_primary_markers_with_patient_support',
                            'r_scores_TCGA': 'r_primary_vs_pseudobulk_scores',
                            'patients_used': 'n_patients_used'}),
            2: dict(heading='Reference gene-set definitions',
                    replace=clean_reference_gene_sets,
                    rename={'provenance_class': 'gene_set_source_type'},
                    values={'provenance_class': {
                        'published': 'published', 'published, modified': 'adapted',
                        'modified': 'adapted', 'assembled here': 'study-defined',
                        'assembled': 'study-defined', 'ad hoc': 'study-defined'}},
                    why='neutral provenance categories; no study-defined panel is called '
                        'published, and the development history stays in the backup copy'),
        }),

    # ------------------------------------------------------------------------------------- S8b
    'Table S8b': dict(
        title='TME population definitions, state assignments and their stability',
        caption='Assignments combine a marker score against the population definition with the correlation '
                'of each state’s profile to population centroids computed with that state left out; the '
                'automated procedure reassigns only where both favour the same alternative. Manual review then '
                'moved four states, among them Myeloid_10 to GPNMB+ TAM on marker expression despite '
                'discordant profile similarity, and Myeloid_21 to monocyte on the same per-patient test, a '
                'decision taken after its effect on the nodal associations was known. Sensitivity covers 2,700 '
                'annotation-threshold combinations and alternative mappings: all 12 abundance associations '
                'hold, whereas nodal associations involving fibroblasts and monocytes vary with assignment. '
                'Models follow Table S9a, BH-corrected within each scenario.',
        footnote='Notes. Two of the five annotation thresholds were chosen after their effect '
                 'could be seen, so the sensitivity subsections report the stability of the '
                 'mapping rather than of the threshold setting. Myeloid_10 and Myeloid_21 are '
                 'unresolved by the automated procedure at every threshold setting.',
        footnote_why='the detail needed to read the support fractions',
        blocks={
            0: dict(heading='Population definitions',
                    drop=['population_kind'],
                    drop_why={'population_kind': 'not an analytic grouping'},
                    rename={'contradictory_markers': 'contrasting_markers',
                            'hard_exclusions': 'lineage_exclusion_rules'},
                    why='the constituent states are in the state-assignment subsection, not here'),
            1: dict(heading='State assignments',
                    replace=state_assignment_block,
                    order=['state_id', 'state_name', 'compartment', 'final_population',
                           'marker_supported_population', 'marker_score_for_final_population',
                           'profile_supported_population', 'profile_r_for_final_population',
                           'annotation_note'],
                    why='cut to the final assignment and the two lines of evidence behind it: the '
                        'best-alternative scores and their differences, the separate positive and '
                        'negative z-scores, the detection maxima, the per-state exclusion flags, '
                        'and the marker list and literature reference repeated on all 87 rows, '
                        'are either recoverable, held in the population-definition subsection, or '
                        'in the released analysis outputs'),
            2: dict(heading='Assignment stability across annotation thresholds',
                    drop=['grid_points', 'stable', 'modal_equals_frozen', 'prior_population',
                          'distribution'],
                    drop_why={
                        'grid_points': 'constant 2,700; stated in the caption',
                        'stable': 'recoverable from the retained proportions',
                        'modal_equals_frozen': 'recoverable from the retained proportions',
                        'prior_population': 'documented in the sensitivity subsection',
                        'distribution': 'verbose internal string; the proportions are retained'},
                    rename={'frozen_population': 'final_population',
                            'frozen_share': 'fraction_of_settings_supporting_final_population',
                            'modal_share': 'fraction_of_settings_supporting_modal_population'},
                    why='the assignment under evaluation is the final published one, and the '
                        'column names say which quantity each fraction is of'),
            3: dict(heading='Population associations under alternative state assignments',
                    rename={'abundance_flips': 'changes_in_FDR_significant_abundance_results',
                            'N1_flips': 'changes_in_FDR_significant_nodal_results',
                            'abundance_significant': 'n_FDR_significant_abundance_results',
                            'N1_significant': 'n_FDR_significant_nodal_results',
                            'populations': 'n_populations'},
                    values={'scenario': {
                        'published mapping': 'final published mapping (reference)',
                        'curated prior, unaudited': 'initial curated mapping, before reassignment',
                        'grid modal mapping': 'mapping given by most annotation-threshold settings',
                        'both dropped': 'Myeloid_10 and Myeloid_21 both removed from the '
                                        'population layer'}},
                    why='scenario names describe the alternative assignment rather than the '
                        'implementation; every change a scenario makes is retained, including '
                        'those that are not favourable'),
        }),

    # ------------------------------------------------------------------------------------- S9a
    'Table S9a': dict(
        title='Associations of cellular signatures with nodal metastasis and extrathyroidal '
              'extension',
        caption='The primary nodal endpoint requires at least one documented examined lymph node (n = 360, of '
                'which 207 pN1); all-comers nodal status and extrathyroidal extension are evaluated separately. '
                'Odds ratios are per standard deviation of the signature score. Covariates and multiple-testing '
                'families are in Methods. Non-significant associations are retained.',
        blocks={
            0: dict(heading='Primary nodal endpoint',
                    rename={'kind': 'signature_type', 'n_pos': 'n_pN1',
                            'lo': 'OR_CI_lower95', 'hi': 'OR_CI_upper95'}),
            1: dict(heading='Alternative endpoints and covariate adjustments',
                    drop=['signature_name'],
                    drop_why={'signature_name': 'duplicate historical label; state_id and the '
                                                'final label are retained'},
                    rename={'OR_lower95_unadj': 'OR_CI_lower95_unadj',
                            'OR_upper95_unadj': 'OR_CI_upper95_unadj',
                            'OR_lower95_adj': 'OR_CI_lower95_adj',
                            'OR_upper95_adj': 'OR_CI_upper95_adj',
                            'OR_comp': 'OR_composition_adjusted',
                            'OR_lower95_comp': 'OR_CI_lower95_composition_adjusted',
                            'OR_upper95_comp': 'OR_CI_upper95_composition_adjusted',
                            'p_comp': 'p_composition_adjusted',
                            'FDR_comp': 'FDR_composition_adjusted'}),
        }),

    # ------------------------------------------------------------------------------------- S9b
    'Table S9b': dict(
        title='Cohort selection for nodal-metastasis analyses',
        caption='The primary endpoint includes 360 cases, 207 pN1 and 153 pN0. The 279-patient figure elsewhere '
                'in this supplement is the complete-case cohort for the published-BRS model, not the primary '
                'nodal cohort.',
        why='the caption gave n = 279 for the primary nodal endpoint; the patient-flow rows were '
            'already correct at n = 360',
        blocks={
            0: dict(heading='Patient selection'),
            1: dict(heading='Nodal status by number of examined nodes',
                    rename={'pct_pN1': 'pN1_percent'}),
            2: dict(heading='Characteristics by documented nodal examination',
                    rename={'mean_examined': 'value_examined',
                            'mean_not_examined': 'value_not_examined'},
                    why='the rows mix proportions and means, so the headers no longer say mean'),
        }),

    # ------------------------------------------------------------------------------------ S10a
    'Table S10a': dict(
        title='External evaluation of nodal-metastasis associations',
        caption='The 43 fine-grained signatures associated with the primary nodal endpoint (BH FDR < 0.05; 36 '
                'states and seven cell-restricted pathways), evaluated in TCGA-THCA, GSE60542 and GSE153659. '
                'Age- and sex-adjusted models are used where the covariates are available; the full-covariate '
                'model is available in TCGA only, so these are not the selection model. Signed AUROC shifts are '
                'oriented to the direction of the TCGA primary-endpoint association, so a positive shift means '
                'the external association runs in the same direction as in TCGA. Intervals come from stratified '
                'patient-level bootstrap resampling and P values from 1,000 patient-label permutations. The '
                'between-cohort contrast is reported for the unselected 103-state set.',
        why='the 58-signature rows are superseded',
        blocks={
            0: dict(heading='Signature-level external evaluation',
                    rename={'tcga_direction': 'TCGA_primary_OR_direction',
                            'lo_unadj': 'OR_CI_lower95_unadj', 'hi_unadj': 'OR_CI_upper95_unadj',
                            'OR_shared': 'OR_age_sex_adjusted',
                            'lo_shared': 'OR_CI_lower95_age_sex_adjusted',
                            'hi_shared': 'OR_CI_upper95_age_sex_adjusted',
                            'p_shared': 'p_age_sex_adjusted',
                            'FDR_shared': 'FDR_age_sex_adjusted',
                            'OR_full': 'OR_full_covariates', 'p_full': 'p_full_covariates',
                            'FDR_full': 'FDR_full_covariates',
                            'kind': 'signature_type', 'n_pos': 'n_pN1',
                            'genes_available_pct': 'pct_signature_genes_available'},
                    why='same_direction_as_TCGA is a concordance measure and is retained'),
            1: dict(heading='Cohort-level summary',
                    rename={'n_pos': 'n_pN1',
                            'frac_same_direction': 'fraction_signatures_same_direction_as_TCGA',
                            'median_gene_coverage': 'median_pct_signature_genes_available'}),
            2: dict(heading='Patient-bootstrap and permutation results',
                    rename={'boot_lo95': 'bootstrap_CI_lower95',
                            'boot_hi95': 'bootstrap_CI_upper95',
                            'p_one_sided_same_direction':
                                'p_one_sided_shift_in_TCGA_direction'},
                    why='the previous heading described concordance by compartment, which is in '
                        'Table S10b'),
            3: dict(heading='Mean shifts by cohort, unselected 103-state set',
                    drop_rows=lambda d: d.signature_set.astype(str).str.contains('58'),
                    why_rows='the 58-signature set is superseded by the 43 evaluated here; rows '
                             'kept in backup',
                    rename={'n_pos': 'n_pN1', 'boot_lo95': 'bootstrap_CI_lower95',
                            'boot_hi95': 'bootstrap_CI_upper95', 'boot_se': 'bootstrap_SE',
                            'frac_same_direction': 'fraction_signatures_same_direction_as_TCGA',
                            'median_gene_coverage': 'median_pct_signature_genes_available'}),
            4: dict(heading='Between-cohort differences in mean signed AUROC shift, unselected 103-state set',
                    drop_rows=lambda d: d.signature_set.astype(str).str.contains('58'),
                    why_rows='no 43-specific between-cohort contrast was computed, and the '
                             '58-specific one must not be relabelled; the unselected 103-state '
                             'rows support the reported claim and are retained',
                    drop=['excludes_zero'],
                    drop_why={'excludes_zero': 'readable from the retained interval'},
                    rename={'diff_lo95': 'difference_CI_lower95',
                            'diff_hi95': 'difference_CI_upper95',
                            'p_two_sided_diff_zero': 'p_two_sided_difference_from_zero'}),
        }),

    # ------------------------------------------------------------------------------------ S10b
    'Table S10b': dict(
        title='Sensitivity analyses and statistical power of the external evaluation',
        caption='The subtype measure throughout is the reconstructed BRAF-like score, the only one that can be '
                'projected into the external cohorts; its nodal AUROC is oriented so that values above 0.5 mean '
                'BRAF-like tumours are more often pN1, with a two-sided Mann-Whitney P value. The TCGA row is '
                'the harmonised comparison cohort of 393 patients with age, sex and nodal status documented '
                '(225 pN1), larger than the 360 of the primary association model, which additionally requires '
                'tumour purity and BRAF V600E status, and distinct from the 279 with a published BRAF-RAS '
                'score. Signature counts of 43 are the 43 significant under the primary TCGA endpoint, '
                'concordant by construction in TCGA itself.',
        blocks={
            0: dict(heading='Estimated power for TCGA-like shifts',
                    rename={'n_pos': 'n_pN1',
                            'power_at_TCGA_effect': 'power_at_TCGA_effect_size',
                            'min_shift_with_80pct_power': 'minimum_shift_with_80pct_power'},
                    why='these are summary statistics, not a full effect-size grid'),
            1: dict(heading='Directional concordance by compartment',
                    rename={'n': 'n_signatures',
                            'frac_same_direction': 'fraction_same_direction_as_TCGA'}),
            2: dict(heading='Discovery association strength and external AUROC shift',
                    rename={'n': 'n_signatures'},
                    why='the previous heading described external cohort characteristics'),
            3: dict(heading='Subtype discrimination, concordance and cohort case mix',
                    drop=['control_detects_nodal_status'],
                    drop_why={'control_detects_nodal_status': 'binary judgement from a threshold; '
                                                              'the AUROC and P value are retained'},
                    rename={'control_BRAF_like_AUROC':
                                'reconstructed_BRAF_like_score_AUROC_for_nodal_status',
                            'control_p': 'p_mann_whitney_reconstructed_BRAF_like_score',
                            'n_node_positive': 'n_pN1',
                            'atlas_mean_signed_AUROC_shift': 'mean_signed_AUROC_shift',
                            'atlas_signatures_concordant_of_43':
                                'n_signatures_shifted_as_in_TCGA_of_43',
                            'pct_pT3_4_in_node_negative_arm':
                                'pct_pT3_pT4_among_node_negative_patients',
                            'pct_ETE_in_node_negative_arm':
                                'pct_ETE_among_node_negative_patients',
                            'state_subtype_structure_rho_vs_TCGA':
                                'across_state_rho_vs_TCGA'},
                    why='the subtype measure is the reconstructed score, the only one projectable '
                        'into the external cohorts, and the columns are named for it'),
            4: dict(heading='Evaluation of all 103 state signatures, unselected',
                    drop_rows=lambda d: d.signature_set.astype(str).str.contains('58'),
                    why_rows='superseded 58-signature rows; kept in backup. The unselected '
                             '103-state analysis is retained',
                    rename={'n_pos': 'n_pN1', 'boot_lo95': 'bootstrap_CI_lower95',
                            'boot_hi95': 'bootstrap_CI_upper95', 'boot_se': 'bootstrap_SE',
                            'frac_same_direction': 'fraction_signatures_same_direction_as_TCGA',
                            'median_gene_coverage': 'median_pct_signature_genes_available'}),
            5: dict(heading='Split-sample assessment of selection-associated optimism',
                    rename={'optimism': 'selection_associated_difference',
                            'held_out_lo95': 'held_out_CI_lower95',
                            'held_out_hi95': 'held_out_CI_upper95',
                            'median_n_selected': 'median_n_signatures_selected'}),
        }),

    # ------------------------------------------------------------------------------------ S10c
    'Table S10c': dict(
        title='Reconstruction and evaluation of the BRAF\u2013RAS expression score',
        caption='Agreement is reported on the 391 patients carrying both scores. Lin’s concordance correlation '
                'falls within driver subgroups because the published score is near constant there, so '
                'categorical agreement is reported alongside it.',
        why='the caption promised direct published-versus-reconstructed agreement, which the Results '
            'quote but the workbook did not contain; restored from existing output',
        add_blocks=[
            (0, 'Agreement between the reconstructed and published scores', brs_agreement,
             'restored from v3_invasion/brs_validation/table_rbrs_vs_published.tsv, '
             'table_categorical_by_subgroup.tsv and table_crossfit.tsv, cited at '
             'Manuscript_v5.md:435-440'),
            (1, 'Agreement by number of genes in the reconstruction', brs_gene_count_sensitivity,
             'restored from v3_invasion/brs_validation/table_gene_count_sensitivity.tsv, cited at '
             'Manuscript_v5.md:437'),
        ],
        blocks={
            0: dict(heading='Reconstructed score distributions and gene coverage',
                    rename={'gene_coverage_pct': 'pct_score_genes_available',
                            'pct_BRAF_like_by_sign': 'pct_BRAF_like_by_score_sign'}),
            1: dict(heading='Discrimination of nodal status by subtype score',
                    rename={'n_N1': 'n_pN1', 'mean_N0': 'mean_score_pN0',
                            'mean_N1': 'mean_score_pN1',
                            'AUROC_subtype_for_N1': 'AUROC_subtype_score_for_nodal_status',
                            'p_mannwhitney': 'p_Mann_Whitney'},
                    why='the previous heading described gene coverage by cohort'),
            2: dict(heading='State\u2013subtype correlations across cohorts',
                    rename={'Unnamed: 0': 'state_id'}),
            3: dict(heading='Concordance of state\u2013subtype correlations with TCGA',
                    rename={'spearman_vs_TCGA': 'spearman_rho_vs_TCGA'}),
            4: dict(heading='Expression centroids used to reconstruct the score'),
            5: dict(heading='Reconstructed scores per TCGA patient',
                    rename={'patientId': 'patient_id'},
                    why='published scores are not in this subsection, so the heading no longer '
                        'says so'),
            6: dict(heading='Sensitivity of across-state associations to score construction and '
                            'patient inclusion',
                    rename={'due_to_score_construction':
                                'difference_between_score_definitions_on_same_patients',
                            'due_to_patient_inclusion':
                                'difference_between_patient_subsets',
                            'rho_published': 'across_state_rho_published_score',
                            'rho_rBRS_same_patients':
                                'across_state_rho_reconstructed_same_patients',
                            'rho_rBRS_full_cohort':
                                'across_state_rho_reconstructed_full_cohort',
                            'base_sig_published': 'n_significant_published_score',
                            'base_sig_rBRS_same_patients':
                                'n_significant_reconstructed_same_patients',
                            'base_sig_rBRS_full_cohort':
                                'n_significant_reconstructed_full_cohort'},
                    why='the column names no longer attribute a cause; this compares across-state '
                        'correlations, not patient-level score agreement'),
            7: dict(heading='Association results across subtype definitions',
                    rename={'n_pos': 'n_pN1',
                            'across_state_rho': 'across_state_spearman_rho',
                            'base_significant': 'n_significant_base_model',
                            'adjusted_significant': 'n_significant_subtype_adjusted',
                            'pct_attenuated_over_50': 'pct_states_attenuated_over_50pct'}),
        }),

    # ------------------------------------------------------------------------------------ S10d
    'Table S10d': dict(
        title='Changes in nodal-metastasis associations following subtype adjustment',
        caption='The primary published-BRS complete-case analysis includes 279 patients; sample sizes for the '
                'other models are given in the table. The columns that vary coefficient and precision '
                'independently are descriptive recalculations, not refitted models.',
        blocks={
            0: dict(heading='State-level associations before and after subtype adjustment',
                    rename={'n_pos': 'n_pN1', 'lo_base': 'OR_CI_lower95_base',
                            'hi_base': 'OR_CI_upper95_base', 'lo_adj': 'OR_CI_lower95_adj',
                            'hi_adj': 'OR_CI_upper95_adj'}),
            1: dict(heading='Attenuation by compartment'),
            2: dict(heading='Coefficient and precision varied independently'),
            3: dict(heading='Patient-bootstrap intervals for median attenuation',
                    rename={'bootstrap_definition': 'resampling_and_state_selection_definition',
                            'lo95': 'bootstrap_CI_lower95', 'hi95': 'bootstrap_CI_upper95'},
                    why='the previous heading described a coefficient-versus-precision comparison, '
                        'which is the preceding subsection'),
            4: dict(heading='State-level associations under alternative covariate adjustments',
                    rename={'n_pos': 'n_pN1'}),
            5: dict(heading='Summary of associations under alternative covariate adjustments',
                    rename={'n_pos': 'n_pN1'}),
            6: dict(heading='Subtype association with nodal metastasis under alternative '
                            'adjustments',
                    rename={'n_pos': 'n_pN1', 'lo': 'OR_CI_lower95', 'hi': 'OR_CI_upper95'}),
        }),

    # ------------------------------------------------------------------------------------ S10e
    'Table S10e': dict(
        title='Sensitivity of across-state correlations to state selection and subtype definition',
        caption='Intervals come from resampling patients and recomputing both quantities, 500 resamples. The '
                'recovered-state subset is the 43 states recovered specifically in external data, a different '
                'selection from the 43 nodal-associated signatures of Table S10a.',
        why='the pre-deduplication rows duplicate the deduplicated ones exactly',
        blocks={
            0: dict(heading='Across-state correlations by state subset',
                    rename={'observed': 'observed_across_state_rho',
                            'boot_mean': 'bootstrap_mean', 'lo95': 'bootstrap_CI_lower95',
                            'hi95': 'bootstrap_CI_upper95', 'n_boot': 'n_patient_bootstraps'},
                    drop_rows=lambda d: d.subset.astype(str).str.contains('pre-dedup'),
                    why_rows='identical in every column to the deduplicated rows, under a label '
                             'claiming 45 states where n_states is 43'),
            1: dict(heading='Across-state correlations by state family',
                    rename={'across_state_rho': 'across_state_spearman_rho'},
                    values={'family': {
                        'ACROSS FAMILIES (median per family)':
                            'Across families (median per family)'}},
                    why='the previous heading described a patient bootstrap'),
            2: dict(heading='Across-state correlations under alternative endpoint and subtype '
                            'definitions',
                    rename={'n_pos': 'n_pN1', 'across_state_rho': 'across_state_spearman_rho'},
                    why='the previous heading described a decomposition'),
            3: dict(heading='Resampled across-state correlations by state subset '
                            '(500 patient bootstraps)',
                    why='verified as patient-bootstrap draws from '
                        'v4_correlation/table_bootstrap_across_state.tsv, not a null distribution'),
            4: dict(heading='Across-state correlations among externally recovered states',
                    drop_rows=lambda d: d.subset.astype(str).str.contains('pre-dedup'),
                    why_rows='duplicates the deduplicated rows exactly',
                    rename={'observed': 'observed_across_state_rho',
                            'boot_mean': 'bootstrap_mean', 'lo95': 'bootstrap_CI_lower95',
                            'hi95': 'bootstrap_CI_upper95', 'n_boot': 'n_patient_bootstraps'}),
            5: dict(heading='Endpoint and subtype sensitivity among recovered states',
                    drop_rows=lambda d: d.subset.astype(str).str.contains('pre-dedup'),
                    why_rows='duplicates the deduplicated rows exactly',
                    rename={'n_pos': 'n_pN1', 'across_state_rho': 'across_state_spearman_rho'}),
        }),

    # ------------------------------------------------------------------------------------ S10f
    'Table S10f': dict(
        title='Sensitivity to score overlap, alternative molecular axes and subtype-only '
              'simulations',
        caption='The co-expression-matched random signatures are substantially more internally coherent than '
                'the real signatures (mean pairwise gene correlation 0.782 against 0.374), which bounds what '
                'that null can exclude: the observed statistic sits inside it rather than beyond it. The '
                'simulations assess compatibility with a subtype-only model; they are not a test of causation.',
        why='the two anonymous rho vectors are summarised and named, and the gene-exclusion and '
            'alternative-axis controls the Methods cite are restored',
        drop_blocks={
            0: 'an unlabelled 300-row rho vector: the expression-matched random-signature null. '
               'Summarised in the restored control subsections; raw draws kept here',
            1: 'an unlabelled 300-row rho vector: the co-expression-matched random-signature null. '
               'Summarised in the restored control subsections; raw draws kept here'},
        add_blocks=[
            (0, 'Across-state statistic under gene exclusions and alternative molecular axes',
             alternative_axis_controls,
             'restored from v3_invasion/brs_validation/coupling/table_across_state_by_score.tsv '
             'and table_alternative_score_validation.tsv, cited at METHODS_v5.md:886-888'),
            (1, 'Across-state statistic against matched random signatures',
             matched_null_summary,
             'the two anonymous rho vectors, summarised and named; empirical tail probability '
             'reported at the precision 300 draws support'),
        ],
        blocks={
            2: dict(heading='Observed statistics and subtype-only simulations',
                    drop=['compatible'],
                    drop_why={'compatible': 'binary verdict from an interval; the observed value, '
                                            'the simulated interval and the tail fractions are '
                                            'retained'},
                    rename={'observed': 'observed_value', 'sim_mean': 'simulation_mean',
                            'sim_lo95': 'simulation_CI_lower95',
                            'sim_hi95': 'simulation_CI_upper95',
                            'pct_sims_at_least_as_extreme_high': 'upper_tail_fraction',
                            'pct_sims_at_least_as_extreme_low': 'lower_tail_fraction'}),
            3: dict(heading='Subtype-only simulation draws',
                    rename={'across_state_rho': 'across_state_spearman_rho',
                            'n_base_significant': 'n_significant_base_model',
                            'n_adjusted_significant': 'n_significant_subtype_adjusted'}),
        }),

    # ------------------------------------------------------------------------------------ S11a
    'Table S11a': dict(
        title='Transcriptional modules of cellular signatures',
        caption='The module-selection criteria and their thresholds are in Methods.',
        blocks={
            0: dict(heading='Module characteristics',
                    drop=['example_states'],
                    drop_why={'example_states': 'full membership is in the next subsection'},
                    rename={'mean_within_module_r': 'mean_within_module_correlation',
                            'rho_with_subtype': 'spearman_rho_with_subtype_score'}),
            1: dict(heading='State-to-module membership',
                    rename={'Unnamed: 0': 'state_id'}),
            2: dict(heading='Clustering sensitivity to module number',
                    rename={'admissible': 'meets_module_selection_criteria',
                            'n_modules_jaccard_ge_075': 'n_modules_with_jaccard_ge_0.75'}),
            3: dict(heading='Clustering sensitivity to linkage method'),
        }),

    # ------------------------------------------------------------------------------------ S11b
    'Table S11b': dict(
        title='Sensitivity of state\u2013subtype correlations to tumour purity and malignant-cell '
              'content',
        caption='Correlations with molecular subtype before and after adjustment for tumour purity, for '
                'estimated malignant-cell content, or for both.',
        blocks={
            0: dict(drop=['retained_pct'],
                    drop_why={'retained_pct': 'percentage retention is misleading where the raw '
                                              'correlation is near zero or reverses sign; all '
                                              'measured correlations are retained'},
                    rename={'label': 'state_label', 'rho_raw': 'spearman_rho_unadjusted',
                            'rho_adj_purity': 'spearman_rho_adjusted_for_purity',
                            'rho_adj_malignant':
                                'spearman_rho_adjusted_for_malignant_content',
                            'rho_adj_both': 'spearman_rho_adjusted_for_both'}),
        }),

    # ------------------------------------------------------------------------------------ S12a
    'Table S12a': dict(
        title='Measurability of cellular signatures in thyroid fine-needle aspirates',
        caption='The exclusions are sequential, so each criterion is applied only to the signatures still '
                'retained. Measurability concerns whether a signature can be read in an aspirate; it does not '
                'establish the cellular origin of the signal.',
        blocks={
            0: dict(heading='Signature-level measurability',
                    replace=split_state_labels,
                    drop=['cls'],
                    drop_why={'cls': 'duplicates compartment'},
                    rename={'FNA_readout': 'measurability_status',
                            'tech_dependent': 'fails_technical_filter',
                            'coh_FNA': 'coordination_FNA', 'null_FNA': 'null_coordination_FNA',
                            'r_tech_FNA': 'r_technical_axis_FNA',
                            'r_hb_FNA': 'r_blood_axis_FNA'},
                    values={'FNA_readout': {
                        'retained, lesion/tissue-derived': 'retained',
                        'coherent only along technical background axis':
                            'excluded: technical correlation',
                        'lost in FNA': 'excluded: insufficient FNA coordination',
                        'coherent but blood-confounded': 'excluded: blood correlation',
                        'not coordinated in tissue':
                            'excluded: insufficient tissue coordination',
                        'too few genes detected': 'excluded: insufficient gene detection'}},
                    why='each status names the criterion the signature failed; measurability does '
                        'not establish cellular origin; states are named by their permanent '
                        'identifier and published label, as in Table S5a, rather than by the '
                        'marker triples the pipeline used before the states were named'),
            1: dict(heading='Sequential signature exclusions'),
            2: dict(heading='Sensitivity to the technical-correlation threshold',
                    rename={'threshold': 'technical_axis_correlation_threshold'}),
            3: dict(heading='Bootstrap stability of the technical filter',
                    drop=['FNA_readout'],
                    drop_why={'FNA_readout': 'recorded in the first subsection'},
                    rename={'Unnamed: 0': 'signature',
                            'bootstrap_pass_frequency': 'technical_filter_pass_frequency',
                            'retained_in_main_analysis': 'final_retention',
                            'passes_axis_filter_in_main': 'passes_technical_filter',
                            'r_tech_FNA': 'r_technical_axis_FNA'},
                    why='44 signatures have an unstable technical-filter classification; that is '
                        'not the same as 44 unstable measurability calls'),
        }),

    # ------------------------------------------------------------------------------------ S12b
    'Table S12b': dict(
        title='Quantification of molecular subtype and thyroid differentiation scores in aspirates',
        caption='Passing a correlation cut-off against the technical and blood axes bounds their influence; it '
                'does not establish independence. The P value for the six missed-lesion aspirates is the exact '
                'two-sided permutation probability for a perfect rank correlation at n = 6, 2/6! = 0.0028.',
        why='an empirical P of exactly zero is reported at the precision the test supports',
        blocks={
            0: dict(heading='Coordination and background correlations',
                    rename={'independent_of_axes': 'passes_background_correlation_filters',
                            'coherence': 'coordination', 'null_median': 'null_coordination_median',
                            'null_p95': 'null_coordination_p95',
                            'rho_technical_axis': 'spearman_rho_technical_axis',
                            'rho_blood_axis': 'spearman_rho_blood_axis'}),
            1: dict(heading='Correlation between the reconstructed BRAF\u2013RAS and thyroid '
                            'differentiation scores',
                    replace=fix_perfect_correlation_p,
                    rename={'spearman_BRS_vs_TDS': 'spearman_rho_BRS_vs_TDS'}),
            2: dict(heading='Bootstrap sensitivity of the molecular scores',
                    rename={'axis_independent_frequency': 'background_filter_pass_frequency',
                            'median_BRS_TDS_rho': 'median_spearman_rho_BRS_vs_TDS',
                            'BRS_TDS_rho_lo': 'spearman_rho_CI_lower95',
                            'BRS_TDS_rho_hi': 'spearman_rho_CI_upper95'}),
        }),

    # ------------------------------------------------------------------------------------ S12c
    'Table S12c': dict(
        title='Malignant-signature discrimination and gene recovery in aspirates',
        caption='14 aspirates: eight cancers and six benign nodules. Per-signature P values are exact two-sided '
                'permutation probabilities over all 3,003 ways of splitting them eight against six, so the '
                'smallest attainable value is 2/3,003 = 0.000666; the composite P values are nominal. '
                'Measurability and lesion discrimination were evaluated in the same aspirates, and the sample '
                'is small: these are not validated diagnostic performance estimates.',
        add_blocks=[(0, 'Discrimination by individual malignant state signature',
                     fna_signature_discrimination,
                     'the per-signature AUROCs and permutation P values that Fig. 7c plots and '
                     'its legend cites were in no table; added to the table that already holds '
                     'the composite scores for the same comparison')],
        blocks={
            0: dict(heading='Discrimination by composite malignant signature score',
                    rename={'AUROC_sampled_vs_benign': 'AUROC_malignant_vs_benign',
                            'p': 'p_nominal'},
                    why='the preceding heading no longer distinguishes this subsection from the '
                        'per-signature one'),
            1: dict(heading='Signature gene recovery',
                    drop=['tier'],
                    drop_why={'tier': 'constant across the retained signatures'}),
        }),

    # ------------------------------------------------------------------------------------ S12d
    'Table S12d': dict(
        title='Recovery of microenvironmental states in single-cell aspirate data',
        caption='Groups are Hashimoto thyroiditis (HT), immune-related adverse event thyroiditis (IRAE) and '
                'histologically normal thyroid. A best-matching cluster is not a one-to-one cell identity: '
                'several signatures may match the same cluster. These samples contain no malignant tissue, so '
                'no malignant state is evaluated here.',
        blocks={
            0: dict(drop=['tier'],
                    drop_why={'tier': 'upstream selection metadata; every state included is from a '
                                      'single retained tier'},
                    rename={'captured': 'meets_state_recovery_criterion',
                            'name': 'state_label',
                            'best_cluster_cells': 'n_cells_in_best_cluster',
                            'share_HT': 'fraction_HT', 'share_IRAE': 'fraction_IRAE',
                            'share_Normal': 'fraction_normal'}),
        }),

    # ------------------------------------------------------------------------------------- S13
    'Table S13': dict(
        title='Sensitivity of nodal and subtype associations to patient-level marker derivation',
        caption='Patient counts and Gini coefficients count only patients contributing at least one cell to the '
                'state.',
        why='corrects a counting error',
        blocks={
            0: dict(heading='State-level association results by marker definition',
                    values={'marker_definition': {
                        'cell-level (primary)': 'cell-level',
                        'patient-level pseudobulk': 'patient-level pseudobulk'}}),
            1: dict(heading='Summary of associations by marker definition',
                    rename={'n_pos': 'n_pN1',
                            'across_state_rho': 'across_state_spearman_rho',
                            'base_significant': 'n_significant_base_model',
                            'adjusted_significant': 'n_significant_subtype_adjusted',
                            'pct_attenuated_over_50': 'pct_states_attenuated_over_50pct'},
                    values={'marker_definition': {
                        'cell-level (primary)': 'cell-level'}}),
            2: dict(heading='Concordance between marker definitions',
                    rename={'same_direction_pct': 'pct_states_same_direction',
                            'both_significant': 'n_significant_under_both',
                            'only_cell_level': 'n_significant_cell_level_only',
                            'only_pseudobulk': 'n_significant_pseudobulk_only',
                            'spearman_logOR': 'spearman_rho_logOR',
                            'spearman_r_subtype': 'spearman_rho_state_subtype_correlation'}),
            3: dict(heading='State representation across patients and datasets',
                    replace=fix_patient_dominance,
                    rename={'n_patients': 'n_patients_contributing_cells',
                            'patient_gini': 'patient_gini_over_contributing_patients'},
                    why='n_patients was 81 for every state because value_counts() on a categorical '
                        'column counts every patient category including zeros; the Gini was '
                        'computed across those zeros'),
            4: dict(heading='Association between state concentration and marker-definition '
                            'disagreement',
                    replace=fix_dominance_vs_disagreement,
                    values={'concentration_metric': {
                        'patient_gini': 'patient_gini_over_contributing_patients'}},
                    why='the two patient_gini rows are recomputed against the corrected metric'),
        }),

    # ------------------------------------------------------------------------------------- S14
    'Table S14': dict(
        title='Assessment of overlapping samples and cell deduplication',
        caption='Observed barcode overlap is compared with the overlap expected by chance; it identifies '
                'candidate duplicate libraries rather than proving identical specimens, and flagged pairs were '
                'confirmed by pseudobulk profile correlation. Five libraries in GSE148673 duplicate five in '
                'GSE193581; all five were removed from external evaluation and retained in discovery, taking '
                'the external cohort from 145,241 cells to 128,340. The compartment counts here precede that '
                'exclusion; the post-exclusion composition is in Table S5b, under a fresh embedding that '
                'reassigns compartments and so is not a row-by-row subtraction from these counts.',
        why='the deduplicated_cells column was not a post-deduplication count',
        blocks={
            0: dict(heading='Cross-dataset cell-barcode overlap',
                    rename={'n_a': 'n_cells_a', 'n_b': 'n_cells_b',
                            'shared': 'n_shared_barcodes',
                            'expected_shared': 'n_shared_barcodes_expected_by_chance',
                            'obs_over_exp': 'observed_over_expected'}),
            1: dict(heading='Dataset accession and study identifiers'),
            2: dict(heading='Compartment-level cell counts before deduplication',
                    drop=['deduplicated_cells'],
                    drop_why={'deduplicated_cells':
                              'read from results/v4_external_dedup/external_cells_obs.tsv.gz, '
                              'which is byte-identical to the pre-deduplication file and still '
                              'contains all 16,901 GSE148673 cells, so the value was never a '
                              'post-deduplication count'},
                    rename={'original_cells': 'n_cells_before_deduplication',
                            'cells_from_GSE148673': 'n_cells_from_GSE148673',
                            'pct_from_GSE148673': 'pct_cells_from_GSE148673'}),
        }),

    # ------------------------------------------------------------------------------------ S15a
    'Table S15a': dict(
        title='Incremental discrimination of nodal metastasis by molecular and cellular predictors',
        caption='Intervals labelled repeat spread are the 2.5th and 97.5th percentiles across cross-validation '
                'repeats, not sampling confidence intervals. The first and the repeat-spread subsections come '
                'from separate runs and differ slightly for the two signature-containing models. The penalty '
                'is tuned and the principal components are fitted within training folds; the signature '
                'scores are standardised, and the imputation medians for blocks 1-3 computed, over the whole '
                'analysis population, without reference to the endpoint.',
        why='the caption no longer implies five models, and the repeat-spread intervals are no '
            'longer presentable as confidence intervals',
        drop_blocks={
            2: 'in-sample McFadden pseudo-R-squared is not evidence of predictive performance, and '
               'no claim rests on it'},
        blocks={
            0: dict(heading='Cross-validated model performance',
                    rename={'model': 'predictor_set',
                            'AUROC_lo': 'CV_repeat_spread_lo',
                            'AUROC_hi': 'CV_repeat_spread_hi'},
                    why='AUROC_lo and AUROC_hi are percentiles across cross-validation repeats '
                        '(model_ladder.py:107-108), not sampling confidence intervals'),
            1: dict(heading='Incremental cross-validated performance',
                    rename={'added': 'added_predictors', 'over': 'reference_model',
                            'delta_AUROC_lo': 'delta_AUROC_repeat_spread_lo',
                            'delta_AUROC_hi': 'delta_AUROC_repeat_spread_hi',
                            'delta_log_loss_lo': 'delta_log_loss_repeat_spread_lo',
                            'delta_log_loss_hi': 'delta_log_loss_repeat_spread_hi'}),
            3: dict(heading='Out-of-bag bootstrap model performance',
                    rename={'model': 'predictor_set', 'n_pos': 'n_pN1',
                            'oob_lo95': 'oob_CI_lower95', 'oob_hi95': 'oob_CI_upper95',
                            'n_oob': 'n_bootstrap_resamples'},
                    why='the previous heading used rung'),
            4: dict(heading='Out-of-bag bootstrap differences in performance',
                    rename={'added': 'added_predictors', 'over': 'reference_model',
                            'oob_lo95': 'oob_CI_lower95', 'oob_hi95': 'oob_CI_upper95',
                            'frac_resamples_improving': 'fraction_resamples_improving'}),
            5: dict(heading='Cross-validation repeat spread across all nine predictor sets',
                    rename={'model': 'predictor_set'},
                    why='this is the complete nine-model run; it does not duplicate the first '
                        'subsection, which covers five and carries log loss and calibration'),
            6: dict(heading='Ridge-penalty tuning summaries',
                    rename={'model': 'predictor_set', 'n_resamples': 'n_resamples_tuned_over',
                            'median_C': 'median_selected_C', 'min_C': 'minimum_selected_C',
                            'max_C': 'maximum_selected_C'}),
        }),

    # ------------------------------------------------------------------------------------ S15b
    'Table S15b': dict(
        title='Composition-adjusted associations and sensitivity of estimated cell fractions',
        caption='Wide and unbounded intervals are retained as estimated. Null results are retained.',
        blocks={
            0: dict(heading='Compartment-fraction associations with nodal metastasis',
                    rename={'n_pos': 'n_pN1', 'lo_base': 'OR_CI_lower95_base',
                            'hi_base': 'OR_CI_upper95_base', 'lo_adj': 'OR_CI_lower95_adj',
                            'hi_adj': 'OR_CI_upper95_adj'}),
            1: dict(heading='Comparison of estimated fractions with tumour purity'),
            2: dict(heading='Concordance of estimated fractions with marker scores',
                    rename={'spearman_fraction_vs_marker_score':
                            'spearman_rho_fraction_vs_marker_score'}),
            3: dict(heading='Deconvolution performance in simulated mixtures',
                    rename={'worst_compartment': 'compartment_with_largest_MAE',
                            'worst_compartment_mae': 'largest_compartment_MAE',
                            'mean_abs_error': 'mean_absolute_error',
                            'fibroblast_mae': 'fibroblast_MAE'}),
            4: dict(heading='Sensitivity to marker-panel size',
                    rename={'spearman_with_50gene_panel':
                            'spearman_rho_vs_50_gene_panel'}),
            5: dict(heading='Sensitivity to cell-fraction parameterisation',
                    rename={'n_pos': 'n_pN1', 'lo_base': 'OR_CI_lower95_base',
                            'hi_base': 'OR_CI_upper95_base', 'lo_adj': 'OR_CI_lower95_adj',
                            'hi_adj': 'OR_CI_upper95_adj'}),
            6: dict(heading='Alternative marker-panel association results',
                    rename={'n_pos': 'n_pN1', 'lo_adj': 'OR_CI_lower95_adj',
                            'hi_adj': 'OR_CI_upper95_adj'}),
        }),
}
