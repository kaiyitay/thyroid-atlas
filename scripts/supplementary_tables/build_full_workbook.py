#!/usr/bin/env python3
"""Assemble the final supplementary-table workbook.

`build_atlas_and_discovery_tables.py` builds the tabs for the atlas and the discovery association analysis
(S1-S9).  This script keeps those, rebuilds the two that depend on the deduplicated external cohort,
and adds the tabs for the subtype, programme-structure, aspirate and sensitivity analyses, so that the
workbook matches the index in `results/v3_figures/supp_tables/SUPPLEMENTARY_TABLES.md`.

No analysis is performed here: every tab is a reformatted result table.

    python3 scripts/supplementary_tables/build_full_workbook.py
"""
import json
import os
import re
import shutil
import subprocess
import sys

import pandas as pd
from openpyxl.styles import Alignment, Font

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = f'{ROOT}/results'
OUTDIR = f'{RES}/v3_figures/supp_tables'
XLSX = f'{OUTDIR}/Supplementary_Tables.xlsx'
TSV = f'{OUTDIR}/tsv'

# tabs built by build_atlas_and_discovery_tables that the revised analyses supersede; they are rebuilt or dropped below
SUPERSEDED = ['Table S5b', 'Table S5d', 'Table S10a', 'Table S10c', 'Table S10d', 'Table S10e',
              'Table S12a', 'Table S12b', 'Table S12c', 'Table S13']
# tabs kept from build_atlas_and_discovery_tables, in workbook order, with any renumbering
KEEP = {'Table S1a': 'S1a', 'Table S1b': 'S1b', 'Table S2': 'S2', 'Table S3a': 'S3a',
        'Table S3b': 'S3b', 'Table S3c': 'S3c', 'Table S4a': 'S4a', 'Table S4b': 'S4b',
        'Table S4c': 'S4c', 'Table S4d': 'S4d', 'Table S5a': 'S5a', 'Table S5c': 'S5c',
        'Table S6': 'S6a', 'Table S7a': 'S7a', 'Table S7b': 'S7b', 'Table S7c': 'S7c', 'Table S8': 'S8a',
        'Table S9a': 'S9a', 'Table S10b': 'S10b'}


def _cite(s):
    """One house style for the "First cited" field, whichever script wrote it."""
    s = re.sub(r'Supp(?:lementary|\.)? ?Figs?\.?', 'Supp. Fig.', s)
    s = re.sub(r'Supp\. Fig\. (\d)', r'Supp. Fig. \1', s)
    s = re.sub(r'\bFig (\d)', r'Fig. \1', s)
    return re.sub(r'\s+', ' ', s).strip()


def _base_meta(contents):
    """Title, legend, first citation and source of each tab build_atlas_and_discovery_tables built, from its Contents sheet.

    build_atlas_and_discovery_tables writes those four fields only into its own Contents sheet, which this script replaces, so
    they are read back here and rewritten into the tab itself.  Every tab in the final workbook then
    opens the same way, whichever script built it.
    """
    hdr = [str(x) for x in contents.iloc[3].tolist()]
    d = contents.iloc[4:].copy()
    d.columns = hdr
    return {str(r['Tab']): (str(r['Title']), str(r['Legend']), str(r['Cited_in']), str(r['Source_files']))
            for _, r in d.iterrows()}


def _rename_base_tsv():
    """build_atlas_and_discovery_tables writes its tsv under its own tab names; KEEP may renumber a tab (S6 -> S6a).

    Rename those files before the mirror is checked, or the renumbered tab loses its tsv.
    """
    for old_tab, new_num in KEEP.items():
        old_n = old_tab.replace('Table ', '')
        if old_n == new_num:
            continue
        for fn in sorted(os.listdir(TSV)):
            m = re.fullmatch(rf'Table_{old_n}(_[0-9a-z]+)?\.tsv', fn)
            if m:
                os.rename(f'{TSV}/{fn}', f'{TSV}/Table_{new_num}{m.group(1) or ""}.tsv')
                print(f'  tsv/{fn} -> tsv/Table_{new_num}{m.group(1) or ""}.tsv')


def _sync_tsv(order, written):
    """Keep tsv/ an exact mirror of the workbook.

    The rebuilt tabs are written here, block by block; the base tabs are written by build_atlas_and_discovery_tables under
    its own tab names.  Anything else in the directory belongs to a tab this workbook no longer
    has, or to an earlier block layout of a tab that now splits differently, so it is removed.
    """
    base = {f'Table_{n}' for n, src in order if src == 'base'}
    for fn in sorted(os.listdir(TSV)):
        if fn in written:
            continue
        m = re.fullmatch(r'(Table_S\d+[a-z]?)(_[0-9a-z]+)?\.tsv', fn)
        if m and m.group(1) in base:
            continue
        os.remove(f'{TSV}/{fn}')
        print(f'  removed stale tsv/{fn}')


def rd(path):
    """Read a result table, accepting a plain or gzipped TSV, or pass a ready frame through."""
    if isinstance(path, pd.DataFrame):
        return path
    p = f'{RES}/{path}'
    if not os.path.exists(p) and os.path.exists(p + '.gz'):
        p += '.gz'
    return pd.read_csv(p, sep='\t')


def _published_mapping_table():
    """The state-to-population mapping the published results use, resolved as population_layer resolves it.

    Resolved through population_layer, not by reading population_mapping_frozen.tsv by name: that file is the
    output of the audit freeze (freeze_population_mapping), while the curator pass (curated_population_mapping) wrote
    population_mapping_final.tsv, which population_layer prefers and which the figures are drawn from. Going
    through the module is what keeps this table from disagreeing with them.
    """
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from state_annotation.population_layer import published_mapping, POP
    comp = {p: c for c, pops in POP.items() for p in pops}
    d = pd.DataFrame([dict(state=s, population=p, compartment=comp.get(p, ''))
                      for s, p in published_mapping().items()])
    return d.sort_values(['compartment', 'population', 'state']).reset_index(drop=True)


def _penalty_summary():
    """The nested ladder records the ridge penalty chosen in each of 7,200 resample x model fits.
    The tab reports the distribution per endpoint and model rather than the draws themselves."""
    d = rd('v5_ladder_nested/table_tuned_penalties.tsv')
    return d.groupby(['endpoint', 'model'], as_index=False).agg(
        n_resamples=('C', 'size'), n_tuned=('C', 'count'),
        median_C=('C', 'median'), min_C=('C', 'min'), max_C=('C', 'max'))


# ---------------------------------------------------------------- new and rebuilt tabs
# (number, title, legend, first cited, sources, [frames])
NEW = [
    ('S6b', 'How each of the seven meta-programmes was named, and every test behind the name',
     'Names: for each programme, the name adopted, the rule that produced it, the basis sentence, '
     'the runner-up set, its three most frequent genes, how many published sets were tested, how '
     'many reached FDR < 0.05 and how many also covered at least a quarter of the smaller gene '
     'list, the coverage achieved, and the programme\'s recurrence. Enrichment: the full '
     'hypergeometric test of all 50 genes of every programme against the 50 MSigDB hallmarks, the '
     'Gavish et al. pan-cancer meta-programmes and the five published sets scored elsewhere here, '
     'with overlap, coverage of each list, P and Benjamini-Hochberg FDR. A programme takes a '
     'published name only where coverage of the smaller list reaches 0.25; significance alone does '
     'not name a programme. Sets whose own name states a tissue or histotype are barred from naming '
     'and are marked. Programmes reaching no set at that coverage keep a descriptive name taken '
     'from their three most frequent genes. The names this replaced, four of which asserted a '
     'histotype or function the overlap does not support, are in the names block.',
     'Results 2; Fig. 2c; Methods (Per-sample meta-programmes and their names)',
     'scripts/state_annotation/metaprogramme_naming.py; v5_states/',
     ['v5_states/table_mp_names.tsv', 'v5_states/table_mp_enrichment.tsv']),

    ('S8b', 'The 32-population layer: assignment of every microenvironmental state, the evidence '
     'for it, and the frozen mapping',
     'Hierarchy: the frozen state-to-population-to-compartment mapping actually used. Evidence: for '
     'each of the 87 states, its marker score for the assigned population and for the best '
     'alternative, the margin, the strongest detection, the profile correlation with the assigned '
     'and the best alternative population centroid over the 2,000 most variable genes, the share of '
     '1,000 gene bootstraps supporting that ordering, any categorical lineage exclusion that fired, '
     'and the verdict. Reference: the positive and contradictory marker panel of every population '
     'with the publication it was taken from. Freeze log: the prior assignment, the frozen '
     'assignment, which states moved, the number of passes to the fixed point and the SHA-256 '
     'prefix of the mapping. A state is reassigned only where the marker test and the profile test '
     'name the same alternative; disagreements and orderings within bootstrap noise are left as the '
     'prior had them and reported as unresolved.',
     'Results 3; Fig. 3; Methods (Biological population layer)',
     'scripts/state_annotation/population_assignment_audit.py; scripts/state_annotation/freeze_population_mapping.py; v5_states/',
     [_published_mapping_table(),
      'v5_states/table_population_assignment_evidence.tsv',
      'v5_states/table_population_marker_reference.tsv',
      'v5_states/table_population_freeze_log.tsv']),

    ('S16', 'Every hard-coded threshold, manual override, curated dictionary and figure-panel '
     'selection in the pipeline',
     'One row per decision: where it is in the code, what was decided, what supports it, whether it '
     'was fixed a priori, computed from the data, or chosen after a downstream result was visible, '
     'whether it materially affects the conclusions, and whether a more objective alternative '
     'exists. Entries marked UNRESOLVED in the last column are the choices that remain open to '
     'judgement. Each code location is verified against the file when the table is built, so an '
     'entry cannot drift from the line it describes.',
     'Methods (Statistics and software)',
     'scripts/supplementary_tables/decision_inventory.py; v5_provenance/',
     ['v5_provenance/table_decision_inventory.tsv']),

    ('S7d', 'State-by-state review the sixteen malignant state names were set from',
     'The complete evidence the curator read before setting each name, one row per malignant '
     'state. Original name before the December 2026 corrections; the marker-based identifier the '
     'state carried in the interim; its top ten ranked marker genes; every reference-programme '
     'score, rank and FDR relevant to the name; concordance with the seven NMF meta-programmes of '
     'Fig. 2c; concordance with published malignant programmes including the pan-cancer '
     'meta-programmes of Gavish et al.; the published literature, with thyroid-specific evidence '
     'kept separate from pan-cancer evidence; the evidence for the original name; the evidence '
     'against it or supporting an alternative; and the name proposed. Two kinds of claim are kept '
     'apart throughout. A claim about a TRANSCRIPTIONAL STATE says the cells run a programme more '
     'or less than other malignant cells of the same patient, which the scores measure and this '
     'table tests. A claim about a HISTOLOGICAL IDENTITY - papillary-like, follicular-like, '
     'basal-like - says the cells resemble a tissue architecture; no histological annotation was '
     'scored anywhere in this work and all sixteen states come from papillary carcinoma, so all '
     'seven such words are recorded as not testable rather than disproved, and all seven were '
     'withdrawn. Candidate names that were considered and rejected are given with the reason, '
     'including the cases where the leading statistical hit was not adopted because its shared '
     'genes are not that set\'s namesake biology. Concordance with a published programme is '
     'concordance and not identity, and the columns are named so.',
     'Results 2; Fig. 2b,d,e; Methods (Naming the malignant states)',
     'scripts/state_annotation/malignant_name_evidence.py; v5_states/',
     ['v5_states/table_malignant_name_review.tsv',
      'v5_states/table_state_annotation.tsv']),

    ('S6d', 'Programme-by-programme review the seven meta-programme names were set from',
     'The companion to S7d for the seven NMF meta-programmes, one row each. The original '
     'gene-triple name; the name the hypergeometric test produced; the label used in the figures '
     'and the text; the top 20 programme genes; how many of the fifty are thyroid follicular '
     'identity genes; recurrence in programmes, samples, patients and datasets; the six strongest '
     'of the 96 reference sets with shared-gene counts and FDR; coverage of the leading set; the '
     'stability of the adopted name over the 252-setting grid of S6c; a biological reading of the '
     'gene content; thyroid-specific and pan-cancer literature kept separate; what is supported; '
     'and what is speculative or a reason for caution. Two points this table records explicitly. '
     'MP2 and MP4 took gene-triple names because they missed the 25%% coverage bar, which is a '
     'property of the reference library rather than of the programmes - coverage is computed '
     'against the smaller gene list, the library holds two thyroid sets of 16 and 13 genes and no '
     'adhesion or junction set shorter than 150 genes - and their gene content is in fact '
     'unambiguous. Conversely, for MP1 and MP2 the set that wins the test is matched on a block of '
     'genes that is not its namesake biology, which is why no name is inherited automatically from '
     'the leading hit.',
     'Results 2; Fig. 2c; Methods (Per-sample meta-programmes and their names)',
     'scripts/state_annotation/metaprogramme_name_evidence.py; v5_states/',
     ['v5_states/table_mp_name_review.tsv']),

    ('S6c', 'Verification of the meta-programme naming: universe, correction, provenance, threshold',
     'Four things that can be wrong in a hypergeometric naming procedure without the result looking '
     'wrong. Provenance: all 96 reference sets with the file each was read from, the source '
     'publication or database, and the genes published against the genes surviving each universe; '
     'none is a hand-made list. Sensitivity: the name every programme takes over 3 gene universes '
     '(the 17,042 atlas genes, the 16,868 detected in at least one malignant thyrocyte, and the '
     '12,365 detected in at least 1% of them), 2 Benjamini-Hochberg scopes (one family per '
     'programme or one over all seven), 2 test families (sets sharing a gene with the programme, or '
     'every set tested including those returning P = 1), 7 coverage bars from 10% to 50% and 3 FDR '
     'cut-offs - 252 settings in all. Stability: per programme, the number of distinct names the '
     'grid produces, the share of settings giving the adopted name, and the full distribution. The '
     'coverage bar is the only one of the five factors that changes a name; the universe changes one '
     '(MP6, between two thyroid-hormone sets); the correction choices change none.',
     'Results 2; Fig. 2c; Methods (Per-sample meta-programmes and their names)',
     'scripts/state_annotation/metaprogramme_naming_verification.py; v5_states/',
     ['v5_states/table_mp_reference_provenance.tsv',
      'v5_states/table_mp_naming_stability.tsv',
      'v5_states/table_mp_naming_sensitivity.tsv']),

    ('S8c', 'Single-cell evidence for the state assignments the audit did not confirm on markers',
     'The nine states the audit leaves unconfirmed on marker evidence - two unresolved (Myeloid_10, '
     'Myeloid_21) and seven supported by profile alone - plus TNK_25, the one state whose assignment '
     'turns on a detection fraction rather than a score. Recurrence: cells, patients, samples, '
     'datasets and tissues, and the largest single-patient and single-dataset share. Patient '
     'preference: the compartment marker test run inside each patient separately, with the winning '
     'population per patient, so that a preference holding in 3 of 19 patients can be told from one '
     'holding in 17. Co-expression: per cell, how many of each candidate population markers are '
     'detected, the co-detection of each pair against what independence predicts, and the Spearman '
     'correlation across the state cells between the two programme scores - negative where a '
     'cluster is two populations mixed, zero or positive where one population carries two '
     'programmes. Doublets: scDblFinder score, decontX contamination, genes and UMI per cell against '
     'the compartment, and a test of whether the cells carrying both programmes have more UMI, more '
     'genes and a higher doublet score than those carrying one. External: CellTypist Immune_All_Low '
     'labels, which were never used to build the atlas, and replication in the independent external '
     'cohort. CD3 in TNK_25: whether its CD3E and CD3D transcript is ambient, tested against the '
     'ambient floor of non-T cells from the same patients, against each cell own decontX estimate, '
     'and by co-detection with CD3D, CD3G, CD2 and TRAC. Conclusions: what the population-level '
     'abundance and nodal-association results do under every alternative assignment of the two '
     'unresolved states, under their exclusion, under the mapping most settings of the annotation '
     'parameters give, and under the unaudited prior.',
     'Results 3; Methods (Biological population layer)',
     'scripts/state_annotation/unresolved_state_evidence.py; scripts/state_annotation/unresolved_state_conclusion_sensitivity.py; v5_states/',
     ['v5_states/table_unresolved_recurrence.tsv',
      'v5_states/table_unresolved_patient_preference.tsv',
      'v5_states/table_unresolved_coexpression.tsv',
      'v5_states/table_unresolved_qc.tsv',
      'v5_states/table_unresolved_external.tsv',
      'v5_states/table_tnk25_cd3_evidence.tsv',
      'v5_states/table_unresolved_conclusion_summary.tsv',
      'v5_states/table_unresolved_conclusion_sensitivity.tsv']),

    ('S8d', 'Stability of the population assignment across the annotation parameters',
     'The frozen mapping is the fixed point of the audit at one setting of five thresholds, two of '
     'which were chosen after their effect could be seen, so what is reported here is not the '
     'setting but the stability. Leave-one-out check: for every state, the correlation with its own '
     'population centroid computed with the state left out, as the audit computes it, beside the '
     'value the same correlation would take if the state were left in, and the inflation that '
     'leakage would have produced; the audit numbers are asserted equal to the leave-one-out ones '
     'when the table is built. Gene bootstrap against patient jackknife: for every state where the '
     'profile prefers a population other than the assigned one, the share of 1,000 gene bootstraps '
     'and the share of leave-one-patient-out refits in which that preference holds. Grid: the whole '
     'audit iterated to its fixed point at each of 2,700 parameter settings - lineage exclusion at '
     '0.25 to 0.80, resampling support at 0.80 to 0.99, support measured on genes, on patients or '
     'on both, 500 to 8,000 variable genes, and marker and profile margins - with the mapping each '
     'setting gives. Stability: per state, the share of settings placing it in each population. '
     '81 of the 87 states take the same population at every setting; the two moves into the C1Q+ '
     'macrophage population hold at 11% and 40% of settings, and Supplementary Table S8c reports '
     'what the conclusions do under the mapping the remaining settings give. The detection '
     'threshold is not a grid axis because it cannot change a population, which the script asserts.',
     'Results 3; Methods (Biological population layer)',
     'scripts/state_annotation/population_assignment_sensitivity.py; v5_states/',
     ['v5_states/table_centroid_leakage_check.tsv',
      'v5_states/table_profile_support_gene_vs_patient.tsv',
      'v5_states/table_annotation_stability.tsv',
      'v5_states/table_annotation_grid.tsv']),

    ('S4e', 'Provenance of the copy-number evidence behind the malignant call',
     'Per dataset and per patient: untreated malignant-compartment cells, cells with inferred '
     'copy-number support, and the share of all supported cells each contributes. Thresholds: the '
     'per-patient correlation threshold and reference-cell count actually used, where recorded. '
     'Quality: per label, cells retained, median genes per cell and copy-number-positive rate, with '
     'the complexity threshold that excluded four of the twenty labels.',
     'Results 2; Methods (Identification of inferred malignant thyrocytes)',
     'scripts/atlas_construction/malignant_call_provenance.py; v4_malignant/',
     ['v4_malignant/table_cnv_provenance_by_dataset.tsv',
      'v4_malignant/table_cnv_provenance_by_patient.tsv',
      'v4_malignant/table_cnv_thresholds_by_patient.tsv',
      'v4_malignant/table_malignant_label_quality.tsv',
      'v4_malignant/table_discarded_label_associations.tsv']),

    ('S5b', 'External single-cell cohort after deduplication, and recovery of every state',
     'The external cohort comprises 18 samples from five datasets and four independent study sources '
     '(128,340 cells) after removal of five libraries duplicated between GSE148673 and GSE193581 '
     '(Table S14). Compartments: cells per compartment and source. Recovery: for each of the 103 '
     'states, the best matching external cluster and its signature AUROC, pooled and per source. A '
     'state is recovered when one cluster of at least 20 cells is recognised at AUROC >= 0.8.',
     'Results 3; Methods (External recovery and specificity of recovery)',
     'scripts/external_validation/external_cohort_qc.py; scripts/external_validation/external_state_recovery.py; v4_external_dedup/',
     ['v4_external_dedup/table_external_compartments.tsv',
      'v4_external_dedup/table_external_state_replication_long.tsv']),

    ('S5d', 'Specificity of external recovery in the deduplicated cohort',
     'For each state: whether it was recovered; whether it remained recovered when every state was '
     'assigned to a different external cluster (one-to-one assignment by the Hungarian algorithm); '
     'and its best AUROC against 1,000 random gene sets matched gene-by-gene to the signature on mean '
     'expression and detection rate (empirical P, Benjamini-Hochberg FDR). A state is recovered '
     'specifically when it meets all three conditions.',
     'Fig. 3f', 'scripts/external_validation/external_recovery_specificity.py; scripts/external_validation/external_recovery_matched_null.py',
     ['v4_external_dedup/specificity/table_external_specificity.tsv']),

    ('S9b', 'Definition of the nodal endpoint',
     'Patient flow from the 505 TCGA-THCA primary tumours to each endpoint. Detection gradient: pN1 '
     'prevalence by number of lymph nodes examined, showing that nodal detection rises steeply with '
     'the extent of examination. Selection: comparison of patients with and without a documented '
     'nodal examination on age, sex, pT, histology, purity, driver mutation and subtype score. The '
     'primary endpoint requires at least one documented examined node (n = 279); the all-comers '
     'definition and thresholds of >= 3 and >= 6 nodes, and N1a and N1b separately, are sensitivity '
     'analyses.',
     'Results 4; Methods (Clinical endpoints)', 'scripts/bulk_association/nodal_endpoint_definition.py; v4_nodal/',
     ['v4_nodal/table_patient_flow.tsv', 'v4_nodal/table_detection_gradient.tsv',
      'v4_nodal/table_n0_selection.tsv']),

    ('S10a', 'Harmonised replication of the nodal associations',
     'One estimand across cohorts: for each of the 43 signatures significant under the primary nodal '
     'endpoint (36 cellular states and 7 cell-restricted pathways), the AUROC of the signature score '
     'for nodal status, signed so that positive values indicate the direction observed in TCGA. The '
     'set is the signatures reaching Benjamini-Hochberg FDR < 0.05 for nodal metastasis in TCGA, in a '
     'logistic regression of the endpoint on the score per SD adjusted for ABSOLUTE purity, age, sex, '
     'BRAF V600E and non-classical histology, with the family being all 119 fine-grained signatures '
     'and the endpoint the primary one, requiring at least one documented examined node (n = 360, 207 '
     'pN1); this is the analysis of Fig. 4a. Per signature: the signed shift and gene coverage in '
     'TCGA, GSE60542 and GSE153659. Summary: the mean signed shift with a bootstrap 95% confidence '
     'interval obtained by resampling patients, the number of signatures concordant in direction, and '
     'one- and two-sided permutation P values obtained by permuting patient labels so that '
     'correlation among signatures is preserved. The mean signed shift is +0.137 and +0.143 in the '
     'two TCGA configurations but -0.076 in GSE60542 and -0.095 in GSE153659, with bootstrap '
     'intervals spanning zero in both external cohorts and 10 of 43 and 7 of 43 signatures concordant '
     'in direction.',
     'Results 4; Methods (Harmonised replication and statistical power)',
     'scripts/external_validation/replication_primary_endpoint.py; v5_replication_primary/',
     ['v5_replication_primary/table_harmonised_per_signature.tsv',
      'v5_replication_primary/table_harmonised_summary.tsv',
      'v5_replication_primary/table_signed_shift_tests.tsv']),

    ('S10c', 'Statistical power of the external cohorts, and concordance by stratum',
     'Power: for a grid of true signed AUROC shifts, the proportion of 500 simulations in which the '
     'one-sided cohort-level test rejects at the 5% level, with signature scores resampled within '
     'each cohort preserving their observed correlation structure. At the TCGA shift of +0.143 the '
     'cohorts have 76% and 65% power; 80% power requires approximately +0.20. Concordance: '
     'directional agreement by compartment and signature class, and the relationship between '
     'discovery effect size and the signed shift.',
     'Results 4; Methods (Harmonised replication and statistical power)',
     'scripts/external_validation/replication_power_and_null.py; scripts/external_validation/harmonised_replication.py',
     ['v4_power/table_detectable_effects.tsv',
      'v5_replication_primary/table_concordance_by_compartment.tsv',
      'v5_replication_primary/table_strength_vs_discrepancy.tsv']),

    ('S10d', 'Projection of a fixed subtype score into the external cohorts',
     'The BRAF-RAS score was projected into both external cohorts using the TCGA gene set, centroids '
     'and procedure, with gene coverage reported and absolute scores not compared across platforms. '
     'Projection: coverage and score distribution per cohort. Nodal: the AUROC of the projected score '
     'for nodal status in each cohort. State-subtype: each state score correlated with the projected '
     'score, against the same correlation in TCGA.',
     'Fig. 5e', 'scripts/external_validation/harmonised_replication.py',
     ['v4_replication/table_subtype_projection.tsv',
      'v4_replication/table_subtype_vs_nodal_by_cohort.tsv',
      'v4_replication/table_state_subtype_correlation_by_cohort.tsv',
      'v4_replication/table_state_subtype_concordance.tsv']),

    ('S10e', 'Validation of the reconstructed BRAF-RAS score against the published score',
     'Agreement between the reconstructed score (rBRS) and the per-sample scores published with the '
     'TCGA thyroid study, on the 391 patients carrying both: Pearson and Spearman correlation, Lin '
     "concordance correlation coefficient, categorical agreement and Cohen kappa, overall and within "
     'BRAF V600E-negative, RAS-mutant and kinase-fusion-positive tumours. Variants: re-derivation at '
     '25, 50, 71, 100 and 200 genes and under cross-fitted derivation. Definition: the gene list, '
     'centroids and scoring parameters. Construction versus inclusion: the two scores compared on the '
     'same patient set, separating differences in score construction from differences in patient '
     'inclusion. All primary analyses use the published score.',
     'Results 5; Methods (Molecular subtype)',
     'scripts/bulk_association/brs_validation.py; scripts/bulk_association/number_reconciliation.py',
     ['v3_invasion/brs_validation/rbrs_definition.tsv',
      'v3_invasion/brs_validation/rbrs_variants_per_patient.tsv',
      'v4_reconciliation/table_construction_vs_inclusion.tsv',
      'v4_reconciliation/table_configurations.tsv']),

    ('S10f', 'Attenuation of the nodal associations after adjustment for molecular subtype',
     'For all 103 states: base and subtype-adjusted odds ratio per standard deviation with 95% '
     'confidence interval, P and FDR; the change in log odds ratio; relative attenuation, computed '
     'where the absolute base log odds ratio is at least 0.10 so that the denominator is bounded away '
     'from zero; the change in standard error and in confidence-interval width; direction changes; and '
     'the variance inflation factor of the signature term. Base and adjusted models are fitted on '
     'identical patient populations with Benjamini-Hochberg correction within a single family of the '
     '103 states. Decomposition: the adjusted z statistic recomputed holding the standard error at its '
     'base value and, separately, holding the coefficient, so that shrinkage of effects is separated '
     'from loss of precision. Bootstrap: resampling patients and recomputing the whole pipeline '
     '(1,000 resamples) under two definitions of the significant set.',
     'Fig. 5d,e', 'scripts/bulk_association/subtype_attenuation.py; v4_attenuation/',
     ['v4_attenuation/table_attenuation_all_states.tsv',
      'v4_attenuation/table_attenuation_by_compartment.tsv',
      'v4_attenuation/table_attenuation_bootstrap.tsv',
      'v4_reconciliation/table_bootstrap_definitions.tsv']),

    ('S10g', 'The relationship between nodal association and subtype correlation across states',
     'The across-state statistic is the Spearman correlation, across the 103 state signatures, '
     'between each state base-model nodal log odds ratio and the Spearman correlation of that state '
     'score with the subtype score. Subsets: the statistic with bootstrap confidence intervals '
     'obtained by resampling patients and recomputing both quantities, overall and within the '
     'malignant, stromal, immune and endothelial compartments, for the specifically recovered states, '
     'and under patient-level signatures. Families: the statistic within state families. '
     'Decomposition: the contribution of each state to the statistic.',
     'Fig. 5c', 'scripts/bulk_association/across_state_bootstrap.py; v4_correlation/',
     ['v4_correlation/table_across_state_by_subset.tsv',
      'v4_correlation/table_across_state_by_family.tsv',
      'v4_correlation/table_across_state_decomposition.tsv',
      'v4_correlation/table_bootstrap_across_state.tsv']),

    ('S10h', 'Alternative explanations for the across-state relationship',
     'Gene overlap between the subtype score and the state signatures, and the statistic under '
     'subtype scores reconstructed with all signature genes excluded and with each compartment genes '
     'excluded. Every alternative construction is validated before its downstream result is '
     'interpreted: genes excluded, original score genes retained, correlation with the published '
     'score and BRAF-versus-RAS driver discrimination are reported for each. Nulls: the statistic '
     'against 200 sets of expression-matched and of co-expression-matched random signatures, with the '
     'internal coherence of each set; the co-expression-matched sets are substantially more coherent '
     'than the real signatures (0.692 against 0.376), which is stated wherever they are used.',
     'Results 5; Methods (Relationship between association and subtype across states)',
     'scripts/bulk_association/brs_state_coupling.py; scripts/external_validation/replication_power_and_null.py',
     ['v4_power/null_expression_matched_primary.tsv',
      'v4_power/null_coexpression_matched_primary.tsv']),

    ('S10i', 'Simulation under a subtype-only model',
     'Nodal status was regressed on the subtype score and clinical covariates alone, outcomes were '
     'simulated from the fitted patient-level probabilities while holding the observed expression '
     'matrix, state signatures and covariates fixed, and the complete state-association and '
     'subtype-adjustment pipeline was rerun on each simulated dataset (1,000 simulations). '
     'Comparison: the observed value, the simulated mean and the simulated 95% interval for all eight '
     'summary statistics. Simulations: the per-simulation values. This assesses compatibility with a '
     'subtype-only model; it is not a test of causation, and the width of the simulated intervals '
     'bounds what it can exclude.',
     'Results 5; Methods (Simulation under a subtype-only model)',
     'scripts/bulk_association/across_state_bootstrap.py',
     ['v4_correlation/table_subtype_only_comparison.tsv',
      'v4_correlation/table_subtype_only_simulations.tsv']),

    ('S10j', 'Suitability of the external cohorts for evaluating a nodal association',
     'Evidence that neither external cohort can adjudicate a nodal association, which is why the '
     'non-replication is reported as uninformative rather than as a negative test. Positive control: '
     'the BRAF-like subtype score, an established predictor of nodal metastasis in papillary thyroid '
     'carcinoma that is independent of this atlas, carried through the identical pipeline; it gives '
     'an AUROC of 0.70 in TCGA but 0.40 in GSE60542 and 0.44 in GSE153659, below chance in both and '
     'significant in neither. Transfer of the scores: the Spearman correlation, across all 103 '
     'states, between each state-to-subtype correlation in TCGA and the same quantity in the '
     'external cohort (0.81 and 0.58), showing the signatures are scored on the external data as '
     'intended so that the failure lies in the nodal contrast and not in the scoring. Composition of '
     'the node-negative arm: the percentage with pT3-4 disease and with extrathyroidal extension, '
     'which in GSE60542 is 55% and 55% against 30% and 19% in TCGA, so its control group already '
     'carries much of the phenotype the signatures measure. None of this is evidence that the '
     'associations replicate; they remain unreplicated.',
     'Results 4; Methods (Harmonised replication and statistical power)',
     'scripts/external_validation/cohort_suitability.py; v5_cohort_suitability/',
     ['v5_cohort_suitability/table_cohort_suitability.tsv']),

    ('S11a', 'Modules of correlated transcriptional programmes',
     'The 103 state scores were correlated across TCGA patients (Spearman) and grouped by '
     'average-linkage hierarchical clustering of the correlation matrix, cut into the two modules '
     'the structure supports; Table S11c gives the selection, which uses the correlation matrix '
     'alone and never the subtype score. Modules: per module, the number of states, the mean '
     'within-module correlation, the compartment composition, and the correlation of the module '
     'score with the subtype score. Assignment: the module of each state. These modules are '
     'defined by covariation across patients; no causal or hierarchical relationship between them is '
     'implied.',
     'Fig. 6a,b', 'scripts/bulk_association/coordinated_programmes.py; v4_coordination/',
     ['v4_coordination/table_covariation_modules.tsv',
      'v4_coordination/table_state_module_assignment.tsv']),

    ('S11b', 'Coupling of microenvironmental states to subtype, adjusted for tumour content',
     'For each non-malignant state, the Spearman correlation with the subtype score and the partial '
     'correlation after rank-residualising both variables on ABSOLUTE purity, on the overall '
     'malignant-programme score, and on both, with the proportion of the raw coupling retained. Where '
     'a partial correlation changes sign relative to its unadjusted value this may reflect '
     'statistical suppression rather than an independent positive association, and it is not '
     'interpreted as one.',
     'Fig. 6c', 'scripts/bulk_association/coordinated_programmes.py',
     ['v4_coordination/table_tme_partial_correlations.tsv']),

    ('S11c', 'Selection of the number of co-variation modules',
     'How many modules the 103 state scores support, decided on the state correlation structure alone '
     'so that the module-subtype correlations of Table S11a cannot be circular: the subtype score '
     'enters nowhere in this table. For k = 2 to 12, the average-linkage partition of the '
     '1 - Spearman distance is scored by silhouette width, and its stability assessed over 1,000 '
     'bootstrap resamples of patients, each of which re-ranks, recomputes the whole correlation '
     'matrix, rebuilds the tree and re-cuts at the same k. Stability is reported as the adjusted '
     'Rand index of the whole partition, as the Hennig clusterwise Jaccard of each module against '
     'its best-matching bootstrap cluster (>= 0.75 stable, < 0.50 dissolved), and as PAC, the share '
     'of state pairs whose co-assignment frequency is neither below 0.10 nor above 0.90. A k was '
     'admissible only if every module reached a Jaccard of 0.75, the median Rand index reached 0.70 '
     'and no module held fewer than three states; among admissible k the highest silhouette was '
     'taken. Only k = 2 was admissible, and it also had the highest silhouette of the range. The '
     'linkage sweep repeats the silhouette under complete and Ward linkage, confirming that the '
     'choice is not an artefact of average linkage.',
     'Fig. 6e; Results 7; Methods', 'scripts/bulk_association/module_count_selection.py; v5_coordination/',
     ['v5_coordination/table_module_count_selection.tsv',
      'v5_coordination/table_module_linkage_sensitivity.tsv']),

    ('S11d', 'Provenance of every reference gene set used for bulk scoring',
     'One row per reference gene set, recording where its genes actually came from. Each set is '
     'classed as published (the genes are the published list, reproduced exactly), derived (genes '
     'taken from a named paper that defines no such set, assembled here from what the paper '
     'mentions) or ad hoc (a canonical marker panel assembled for this study, matching no published '
     'list). For each set the table gives the publication or database and the table or figure the '
     'list was read from, the published list itself where one exists, the number of genes published '
     'against the number retained here, any symbol updates or exclusions with their reason, the '
     'scoring rule applied, and every deviation from the published signature - including scoring '
     'rules that differ from the original and one set whose name did not match the signature it '
     'contains. Of the 17 curated sets, five reproduce a published list exactly, two are derived '
     'from a paper that publishes no such set, and ten are marker panels with no published source.',
     'Methods', 'scripts/data_preparation/gene_set_provenance.py; v5_provenance/',
     ['v5_provenance/table_gene_set_provenance.tsv']),

    ('S12a', 'Classification of every state in bulk fine-needle aspirates',
     'For each of the 103 states: detection of its genes, internal coherence against a '
     'mean-expression-matched null, correlation with the technical axis (the leading principal '
     'component of the aspirate expression matrix) and with the blood axis (mean haemoglobin-gene '
     'expression), and the resulting class. Filter steps: the contribution of each criterion over the '
     'full set, showing that the technical-axis criterion is the binding constraint. Sensitivity: '
     'retention as the axis threshold moves from 0.4 to 0.8 and with no axis filter.',
     'Fig. 7a; Supp Fig 12a,b', 'scripts/fna_analysis/fna_retention.py; scripts/fna_analysis/fna_measurability.py',
     ['v4_fna/table_state_classification.tsv', 'v4_fna/table_retention_filter_steps.tsv',
      'v4_fna/table_threshold_sensitivity.tsv']),

    ('S12b', 'Stability of aspirate retention under resampling',
     'Because the background axes are estimated from the same 20 aspirates, the binding criterion was '
     'bootstrapped: aspirates were resampled with replacement, the technical axis re-estimated within '
     'each resample, and the criterion re-applied, over 1,000 resamples. Per state: the frequency with '
     'which it passes. States passing in 20-80% of resamples are described as having an unstable '
     'classification.',
     'Supp Fig 12c', 'scripts/fna_analysis/fna_measurability.py', ['v4_fna/table_bootstrap_retention.tsv']),

    ('S12c', 'Measurability of the BRAF-RAS and thyroid differentiation scores in aspirates',
     'Both scores were projected into the aspirates using the fixed TCGA gene sets, centroids and '
     'procedure. Coherence and axes: gene coverage, internal coherence against a 1,000-set '
     'mean-expression-matched null, and correlation with the technical and blood axes. Construct '
     'check: the correlation between the two scores, which is positive in tissue, recomputed in the '
     'aspirates overall and by lesion-sampling group, since aspirate genotypes are unavailable. '
     'Bootstrap: the frequency with which each score passes the axis criterion and exceeds the null, '
     'and the bootstrap distribution of the correlation between them. These analyses assess whether a '
     'transcriptional axis can be read from an aspirate; they do not constitute a validated molecular '
     'classification, and the aspirates carry no nodal outcome.',
     'Fig. 7b', 'scripts/fna_analysis/fna_subtype_measurability.py; v4_fna_subtype/',
     ['v4_fna_subtype/table_coherence_and_axes.tsv', 'v4_fna_subtype/table_construct_check.tsv',
      'v4_fna_subtype/table_bootstrap.tsv']),

    ('S12d', 'Lesion discrimination in aspirates, and gene-level retention',
     'Composite scores (mean of z-scored state scores) compared between aspirates that sampled a '
     'cancer and benign nodules by AUROC with exact permutation P, for the retained malignant states '
     'and for all malignant states. Retention and discrimination were estimated in the same 20 '
     'aspirates, so these results are exploratory and filtering for retention does not improve '
     'discrimination. Genes: per-gene detection and coherence in aspirates against tissue.',
     'Fig. 7c; Supp Fig 12d,e', 'scripts/fna_analysis/fna_measurability.py; scripts/fna_analysis/fna_lesion_sampling.py',
     ['v4_fna/table_composite_comparison.tsv',
      'v3_fna/retention/table_gene_level_retention.tsv']),

    ('S12e', 'Capture of atlas immune states in single-cell aspirates',
     'All 59 atlas immune states (24 T/NK, 25 myeloid, 8 B, 2 plasma) against the single-cell '
     'aspirate data (GSE218743; 14,841 CD45+ cells from 10 samples). Per state: the signature AUROC '
     'for the cluster it separates best, the number of cells in that cluster (best_cluster_cells), '
     'and whether it is captured, defined as AUROC of at least 0.80; 46 of the 59 are. The '
     'best-matching cluster is chosen independently for each state by maximising AUROC and is not '
     'constrained to be unique, so several atlas states may match the same aspirate cluster and the '
     'matching is many-to-one. The abundance columns are a separate and exclusive operation: every '
     'cell is assigned to the single state whose z-scored signature scores highest in it, and the '
     'share is the fraction of that lineage cells per condition, so no cell is counted twice. All '
     'three conditions (Hashimoto thyroiditis, immune-related adverse event thyroiditis, normal '
     'thyroid) are non-malignant; no papillary carcinoma aspirate is included.',
     'Supp Fig 13', 'scripts/fna_analysis/scfna_immune_capture.py',
     ['v3_fna/scfna_capture/table_scfna_state_capture.tsv']),

    ('S13', 'Sensitivity of every central analysis to the signature definition',
     'Every central analysis repeated with patient-level signatures in parallel with the frozen '
     'cell-level set, under both nodal endpoints. All states: per state and definition, the base and '
     'subtype-adjusted nodal models, the correlation with the subtype score, and the relative '
     'attenuation. Summary: per definition and endpoint, the across-state statistic, the numbers of '
     'states significant before and after adjustment, and the median odds ratio and attenuation. '
     'Agreement: the Spearman correlation of per-state log odds ratios and of per-state subtype '
     'correlations between definitions, and directional concordance. Dominance: each state '
     'concentration across patients and datasets (largest contributing patient and dataset, and the '
     'Gini coefficient of the patient distribution) against the magnitude of per-state disagreement. '
     'The cell-level set was designated primary in advance as the frozen pre-specified set.',
     'Results 8; Methods (Sensitivity to signature definition)',
     'scripts/bulk_association/pseudobulk_signature_sensitivity.py; v4_pseudobulk/',
     ['v4_pseudobulk/table_both_definitions_all_states.tsv',
      'v4_pseudobulk/table_definition_summary.tsv', 'v4_pseudobulk/table_agreement.tsv',
      'v4_pseudobulk/table_patient_dominance.tsv',
      'v4_pseudobulk/table_dominance_vs_disagreement.tsv']),

    ('S14', 'Sample provenance and the cross-dataset duplicate screen',
     'Series-matrix and SOFT records were parsed for all 17 single-cell datasets and compared field '
     'by field with the sample annotation used in the atlas. Every pair of the 139 libraries was then '
     'screened for cell-barcode overlap (Jaccard index, flagging threshold 0.30), and flagged pairs '
     'were confirmed by correlation of library pseudobulk profiles against mismatched pairs from the '
     'same disease entity. Flagged: the confirmed pairs. Top: the highest-overlap pairs. Sources: the '
     'grouping of datasets into independent study sources by publication. Accounting: the external '
     'cell counts before and after deduplication. Five libraries in GSE148673 are identical to five '
     'in GSE193581; they were removed from external validation and retained in discovery, where they '
     'contributed to defining the states.',
     'Results 3; Methods (Sample provenance and duplicate detection)',
     'scripts/data_preparation/sample_provenance.py; v4_provenance/',
     ['v4_provenance/table_barcode_overlap_flagged.tsv',
      'v4_provenance/table_barcode_overlap_top.tsv', 'v4_provenance/table_dataset_sources.tsv',
      'v4_reconciliation/table_external_cell_accounting.tsv']),

    # ---- S15: the robustness and limitation analyses. Each was described in
    # supp_tables/SUPPLEMENTARY_TABLES_v5.md and cited in the text, but no tab was ever built;
    # the result files existed throughout. Sources and scope follow those index rows.
    ('S15a', 'Replication shift by cohort under a patient-level bootstrap',
     'Block 1: mean signed AUROC shift for each cohort over the frozen replication set, with a '
     'stratified patient-level bootstrap interval, the standard error, the fraction of signatures '
     'oriented in the TCGA direction and the median gene coverage. AUROC is oriented so that > 0.5 '
     'means the signature is higher in node-positive tumours, and the shift is AUROC - 0.5. Block 2: '
     'the difference between TCGA and each external cohort with its interval and a two-sided '
     'patient-level permutation test, for both TCGA nodal definitions. The interval is the '
     'uncertainty of the difference, not of either cohort alone.',
     'Results 4; Methods (Replication)',
     'scripts/external_validation/replication_shift_uncertainty.py; v5_replication/',
     ['v5_replication/table_shift_patient_bootstrap.tsv',
      'v5_replication/table_shift_difference.tsv']),

    ('S15b', 'Selection on discovery significance',
     'The frozen set was chosen for significance in TCGA and then evaluated there, so its TCGA effect '
     'is biased upward. Two checks bound that bias. Block 1: the same estimands over all 103 atlas '
     'states, unselected, alongside the frozen set for comparison - the rows of block 1 of S15a are '
     'repeated here so the two signature sets can be read side by side. Block 2: a split-sample TCGA '
     'estimate - signatures selected in one half and evaluated in the other, repeated over splits - '
     'giving the held-out shift, its interval, and the optimism (selection half minus held-out half).',
     'Results 4; Methods (Replication)',
     'scripts/external_validation/replication_shift_uncertainty.py; v5_replication/',
     ['v5_replication/table_shift_patient_bootstrap.tsv',
      'v5_replication/table_split_sample_tcga.tsv']),

    ('S15c', 'Attenuation across every nodal definition and covariate set',
     'Block 1: every state under four nodal definitions crossed with four covariate sets - sixteen '
     'endpoint-by-covariate combinations - with patients and nodal events for each model as actually '
     'fitted, the odds ratio per standard deviation before and after subtype adjustment, their '
     'standard errors and p values, Benjamini-Hochberg FDR within each combination, and the relative '
     'attenuation. The covariate sets add pT stage and tissue-source site to purity, age, sex, BRAF '
     'V600E and histology. Block 2: the same sixteen combinations summarised - states significant at '
     'FDR < 0.05 before and after adjustment, median odds ratios and the smallest adjusted p value. '
     'No state reaches FDR < 0.05 after subtype adjustment in any combination. Block 3: the subtype '
     'association itself under the same sixteen, which is stable to stage and centre but weakens as '
     'nodal ascertainment tightens.',
     'Results 4; Methods (Ascertainment)',
     'scripts/bulk_association/nodal_ascertainment.py; v5_ascertainment/',
     ['v5_ascertainment/table_attenuation_by_endpoint_and_covariates.tsv',
      'v5_ascertainment/table_ascertainment_summary.tsv',
      'v5_ascertainment/table_subtype_under_covariate_sets.tsv']),

    ('S15d', 'The across-state statistic on the deduplicated recovered states',
     'Block 1: the across-state relationship on the specifically recovered states after '
     'deduplication, against the pre-deduplication list and the full set, each with a bootstrap '
     'interval over states. Block 2: the same statistic in all four configurations of endpoint and '
     'subtype measure, with patients and nodal events. The deduplicated subset is the test that the '
     'relationship does not rest on states that reproduce least well in independent data.',
     'Results 5', 'scripts/bulk_association/recovered_state_statistic.py; v5_recovered/',
     ['v5_recovered/table_across_state_by_recovery_list.tsv',
      'v5_recovered/table_across_state_recovered_configurations.tsv']),

    ('S15e', 'The predictive model ladder',
     'Everything about the model ladder, in one table. Five models: clinical covariates alone; plus '
     'BRAF V600E mutation status; plus '
     'the subtype score; plus the 103 state signatures; and plus both. Ridge-penalised logistic '
     'regression above ten predictors. The penalty is tuned within each training set rather than '
     'once on all 279, and the expression principal components are fitted on the training patients '
     'and applied to those held out, with the inner tuning split grouped on patient so that '
     'bootstrap duplicates cannot straddle a fold. Gene standardisation for the signature scores, '
     'and the imputation medians in blocks 1-3, are computed once over the whole analysis '
     'population; neither uses the endpoint. '
     'Blocks 1-3, cross-validated estimates (5-fold, 10 repeats): AUROC, log loss and calibration '
     'per model; increments computed within each repeat and summarised across repeats; and in-sample '
     'McFadden pseudo-R-squared, flagged as in-sample for the high-dimensional models. '
     'Blocks 4-7, out-of-bag estimates, which are what the figure and the text report: every rung '
     'with its out-of-bag AUROC over 400 patient resamples; each increment with a 95% interval, the '
     'fraction of resamples improving and a two-sided p value; the cross-validation repeat spread '
     'for comparison; and the ridge penalty selected across resamples, summarised per endpoint and '
     'model. Every rung is fitted on the identical resamples, so each increment is a within-resample '
     'difference. The repeat spread describes how the fixed data were partitioned and is not a '
     'confidence interval; the out-of-bag intervals are about an order of magnitude wider. Only the '
     'subtype score qualifies, at +0.061 (95% CI +0.004 to +0.110); adding the 103 state signatures '
     'over subtype gives +0.019 (95% CI -0.061 to +0.089, p = 0.60), not distinguishable from zero. '
     'Block 8 is the superseded run that tuned the penalty once on all 279 patients and fitted the '
     'principal components on the whole population. It is kept for one comparison: under it the '
     'signatures appeared to exceed matched principal components by +0.050, which becomes -0.008 '
     'once every fitted step is confined to the training patients. Increments are differences; a '
     'ratio of two AUROC differences is not a ratio of information content.',
     'Fig. 6d; Results 7; Methods (Predictive model ladder)',
     'scripts/bulk_association/model_ladder.py; scripts/bulk_association/model_ladder_nested.py; scripts/bulk_association/model_ladder_bootstrap.py',
     ['v4_ladder/table_model_ladder.tsv',
      'v4_ladder/table_ladder_increments.tsv',
      'v4_ladder/table_mcfadden.tsv',
      'v5_ladder_nested/table_ladder_with_oob.tsv',
      'v5_ladder_nested/table_increments_patient_bootstrap.tsv',
      'v5_ladder_nested/table_cv_repeat_spread.tsv',
      _penalty_summary(),
      'v5_ladder/table_increments_patient_bootstrap.tsv']),

    ('S15f', 'Compartment content: declared family, deconvolution validation and fibroblast sensitivity',
     'Block 1: the declared family covering all eleven compartments, before and after subtype '
     'adjustment, with Benjamini-Hochberg FDR across the family - the fibroblast association does not '
     'survive correction within it. Block 2: validation of the deconvolution against consensus '
     'ABSOLUTE purity. Block 3: convergent validity, each compartment fraction against an independent '
     'marker score. Block 4: recovery from simulated mixtures at increasing noise. Block 5: '
     'sensitivity to marker-panel size. Block 6: the fibroblast association under four '
     'parameterisations. Block 7: the same family built from marker scores rather than deconvolved '
     'fractions. Blocks 2-5 are why the fibroblast result is reported as bounded rather than '
     'established.',
     'Results 7; Methods (Compartment abundance)',
     'scripts/bulk_association/compartment_abundance.py; v5_abundance/',
     ['v5_abundance/table_abundance_family.tsv',
      pd.DataFrame([json.load(open(f'{RES}/v5_abundance/summary.json'))['validation_absolute_purity']]),
      'v5_abundance/table_convergent_validity.tsv',
      'v5_abundance/table_simulation_recovery.tsv',
      'v5_abundance/table_panel_sensitivity.tsv',
      'v5_abundance/table_fibroblast_parameterisations.tsv',
      'v5_abundance/table_marker_score_family.tsv']),
]


def main():
    if '--no-base' not in sys.argv:
        print('building base tabs (build_atlas_and_discovery_tables) ...')
        shutil.rmtree(TSV, ignore_errors=True)   # rebuilt below, so stale blocks cannot survive
        r = subprocess.run([sys.executable, f'{ROOT}/scripts/supplementary_tables/build_atlas_and_discovery_tables.py'],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f'build_atlas_and_discovery_tables failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')

    base = pd.read_excel(XLSX, sheet_name=None, header=None)
    meta = _base_meta(base['Contents'])
    kept = [(KEEP[t], t, base[t]) for t in base if t in KEEP]
    kept.sort(key=lambda x: (int(''.join(c for c in x[0] if c.isdigit())), x[0]))
    print(f'kept {len(kept)} tabs from build_atlas_and_discovery_tables; {len(SUPERSEDED)} superseded')

    # assemble the revised tabs
    built = []
    for num, title, legend, cited, sources, paths in NEW:
        frames = [rd(p) for p in paths]
        built.append((num, title, legend, cited, sources, frames))
        print(f'  S{num[1:]:<5s} {sum(len(f) for f in frames):>6d} rows  {title[:58]}')

    order = sorted([(n, 'new') for n, *_ in built] + [(n, 'base') for n, *_ in kept],
                   key=lambda x: (int(''.join(c for c in x[0] if c.isdigit())),
                                  ''.join(c for c in x[0] if c.isalpha())))

    os.makedirs(TSV, exist_ok=True)
    _rename_base_tsv()
    contents, written = [], set()
    with pd.ExcelWriter(XLSX, engine='openpyxl') as xl:
        pd.DataFrame().to_excel(xl, sheet_name='Contents', index=False)  # placeholder, filled below
        for num, src in order:
            tab = f'Table {num}'
            frames, body = None, None
            if src == 'base':
                sheet = next(d for n, _t, d in kept if n == num)
                old_tab = next(t for n, t, _d in kept if n == num)
                title, legend, cited, sources = meta[old_tab]
                title = title.split(' | ', 1)[-1]
                body = sheet.iloc[3:]          # drop build_atlas_and_discovery_tables's own title, legend and spacer rows
            else:
                _n, title, legend, cited, sources, frames = next(b for b in built if b[0] == num)
            cited = _cite(cited)
            head = [f'Supplementary {tab} | {title}', legend,
                    f'First cited: {cited}', f'Source: {sources}', '']
            pd.DataFrame([[h] for h in head]).to_excel(xl, sheet_name=tab, index=False, header=False)
            r0 = len(head)
            if body is not None:
                body.to_excel(xl, sheet_name=tab, index=False, header=False, startrow=r0)
            else:
                for i, f in enumerate(frames):
                    f.to_excel(xl, sheet_name=tab, index=False, startrow=r0)
                    r0 += len(f) + 2
                    fn = (f'{tab.replace(" ", "_")}'
                          f'{"" if len(frames) == 1 else f"_{i + 1}"}.tsv')
                    f.to_csv(f'{TSV}/{fn}', sep='\t', index=False)
                    written.add(fn)
            contents.append((tab, title, cited, sources))
        ws = xl.book['Contents']
        ws.cell(1, 1, 'Supplementary Tables')
        ws.cell(2, 1, 'One tab per table; each tab opens with its title, legend, first citation and '
                      'source. The same tables are also in tsv/.')
        for j, h in enumerate(['Tab', 'Title', 'First cited', 'Source'], start=1):
            ws.cell(4, j, h)
        for i, row in enumerate(contents, start=5):
            for j, v in enumerate(row, start=1):
                ws.cell(i, j, v)
        # one look for the whole workbook: bold title, wrapped legend, frozen header
        for sh in xl.book.worksheets:
            sh['A1'].font = Font(bold=True, size=12)
            sh['A2'].alignment = Alignment(wrap_text=True, vertical='top')
            if sh.title == 'Contents':
                for c in sh[4]:
                    c.font = Font(bold=True)
                sh.freeze_panes = 'A5'
            else:
                sh.merge_cells(start_row=2, start_column=1, end_row=2,
                               end_column=min(max(sh.max_column, 1), 12))
                sh.row_dimensions[2].height = 75
                sh.freeze_panes = 'A7'
    _sync_tsv(order, written)
    print(f'\nwrote {XLSX} ({len(order)} tables)')


if __name__ == '__main__':
    main()
