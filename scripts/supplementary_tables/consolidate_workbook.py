#!/usr/bin/env python3
"""Reduce the supplementary workbook to the tables that support the narrative.

`build_atlas_and_discovery_tables` then `build_full_workbook` build the full 58-tab workbook.  That workbook mixes two different things:
tables a reader needs to follow the paper, and audit trails kept so that a discretionary choice
could be checked.  This script is the third and final stage.  It keeps the first kind, folds the
findings of the second kind into the table they bear on, and writes everything it removes to a
backup workbook that stays on disk.

Nothing is recomputed.  Every block written here is a block of the 58-tab workbook, or a
reformat of one (an aggregation of rows already in it, marked as such in the legend).  The one
substantive change is to S9a, which reported only the all-comers nodal endpoint and so did not
contain the primary-endpoint result the paper reports; the primary-endpoint rows are added from
the same fitted models that Fig. 4 plots.

    python3 scripts/supplementary_tables/build_full_workbook.py      # builds the 58-tab workbook
    python3 scripts/supplementary_tables/consolidate_workbook.py    # reduces it to the submitted 30

Outputs
    supp_tables/Supplementary_Tables.xlsx                     the submitted workbook, 30 tables
    supp_tables/backup/Supplementary_Tables_58tab.xlsx        the full build, untouched
    supp_tables/backup/Audit_tables_removed.xlsx              what was taken out, with why
    supp_tables/tsv/                                          mirror of the submitted workbook
"""
import os
import re
import shutil
import subprocess
import sys

import openpyxl
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = f'{ROOT}/results'
OUT = f'{RES}/v3_figures/supp_tables'
XLSX = f'{OUT}/Supplementary_Tables.xlsx'
BACKUP = f'{OUT}/backup'
TSV = f'{OUT}/tsv'


def _read_sheets(path):
    """{sheet: DataFrame} with every cell exactly as Excel stores it.

    Not pd.read_excel: it infers one type per SHEET column, and a sheet here stacks several blocks
    in the same columns.  Where one block has a boolean column and another has a number at the same
    position, pandas unifies them and the number becomes a boolean - in Table S8c column 7 that
    turned the sensitivity analysis's max_abs_OR_change of 0.0 into False.  dtype=object does not
    prevent it.  openpyxl returns the stored value and type, so reading cell by cell does.
    """
    wb = openpyxl.load_workbook(path, data_only=True)
    out = {}
    for sh in wb.sheetnames:
        rows = [[c.value for c in r] for r in wb[sh].iter_rows()]
        width = max((len(r) for r in rows), default=0)
        out[sh] = pd.DataFrame([r + [None] * (width - len(r)) for r in rows]).replace({None: np.nan})
    wb.close()
    return out


def read_workbook(path):
    """Every tab of the full build, split into its blocks.

    build_full_workbook writes four header lines and a spacer, then the blocks, each a header row followed by
    data rows and separated from the next by one blank row.  Returns {tab: (meta, [frames])}.
    """
    raw = _read_sheets(path)
    out = {}
    for tab, d in raw.items():
        if tab == 'Contents':
            continue
        meta = dict(title=str(d.iloc[0, 0]).split(' | ', 1)[-1], legend=str(d.iloc[1, 0]),
                    cited=re.sub(r'^First cited: ', '', str(d.iloc[2, 0])),
                    source=re.sub(r'^Source: ', '', str(d.iloc[3, 0])))
        body = d.iloc[5:].reset_index(drop=True)
        blank = body.isna().all(axis=1)
        spans, start = [], None
        for i in range(len(body)):
            if blank[i]:
                if start is not None:
                    spans.append((start, i))
                    start = None
            elif start is None:
                start = i
        if start is not None:
            spans.append((start, len(body)))
        frames = []
        for s, e in spans:
            b = body.iloc[s:e].reset_index(drop=True)
            b.columns = [str(x) for x in b.iloc[0]]
            frames.append(b.iloc[1:].reset_index(drop=True).dropna(axis=1, how='all'))
        out[tab] = (meta, frames)
    return out


def rd(path):
    p = f'{RES}/{path}'
    if not os.path.exists(p) and os.path.exists(p + '.gz'):
        p += '.gz'
    return pd.read_csv(p, sep='\t')


def primary_endpoint_block():
    """S9a as built reported only the all-comers nodal endpoint (n = 414), so the workbook did not
    contain the primary-endpoint result the paper reports.  These are the same fitted models Fig. 4
    plots: pN1 against pN0 with at least one documented examined node, n = 360, 207 pN1 for the 119
    fine signatures and n = 360 for the 32 population signatures."""
    d = rd('v5_association/table_association_two_resolutions.tsv')
    d = d[d.endpoint == 'N1_strict'].copy()
    d['resolution'] = d.tier.map({'fine': 'signature (103 states + 16 pathways)',
                                  'population': 'population (32)'})
    return d[['signature', 'resolution', 'kind', 'compartment', 'endpoint', 'n', 'n_pos',
              'n_genes', 'AUROC', 'OR', 'lo', 'hi', 'p', 'FDR']].sort_values(
        ['resolution', 'FDR', 'signature']).reset_index(drop=True)


def gene_retention_summary(per_gene):
    """S12d carried one row per signature gene (2,710 rows) behind a claim the paper makes per
    signature.  This counts those rows per signature; no value is recomputed."""
    d = per_gene.copy()
    for c in ('detected_FNA', 'coexpr_FNA', 'retained'):
        d[c] = d[c].astype(str).str.lower().isin(['true', '1', 'yes'])
    g = d.groupby(['signature', 'compartment', 'tier'], as_index=False).agg(
        genes_measured=('gene', 'size'), genes_detected=('detected_FNA', 'sum'),
        genes_coexpressed=('coexpr_FNA', 'sum'), genes_retained=('retained', 'sum'))
    g['fraction_retained'] = (g.genes_retained / g.genes_measured).round(4)
    return g.sort_values('signature').reset_index(drop=True)


KEEP = '<carry forward>'

# (new number, title, legend, first cited, source, [(block caption, origin)])
# origin: (old tab letter, 0-based block index), or a callable returning a frame.
PLAN = [
    ('S1', 'Dataset search, eligibility criteria and screening of every candidate dataset',
     'Block 1: the search, the inclusion and exclusion criteria applied to each hit, and the counts '
     'at every step. Block 2: the criteria as declared, one per row. Block 3: every one of the 91 '
     'candidate datasets with the decision taken and the reason, including the 62 excluded and the '
     'seven identified but not analysed.',
     'Results 1; Methods (Dataset identification)', KEEP,
     [('Search and screening counts', ('S1a', 0)),
      ('Eligibility criteria as declared', ('S1a', 1)),
      ('Every candidate dataset and its decision', ('S1b', 0))]),

    ('S2', KEEP, KEEP, KEEP, KEEP, [(None, ('S2', 0))]),

    ('S3', KEEP, KEEP, KEEP, KEEP, [(None, ('S3c', 0))]),

    ('S4a', 'Evidence behind every inferred malignant-cell call',
     'All of the evidence for the malignant classification in one table. Block 1: inferred '
     'copy-number profile per patient, with the reference used and the correlation thresholds. '
     'Block 2: the basis of the call by dataset and tissue, so that the share resting on expression '
     'alone can be read directly. Block 3: the proportion of paratumour thyrocytes crossing each '
     'criterion, which bounds the false-positive rate, and block 4: the paratumour samples flagged '
     'for tumour contamination and excluded from reference comparisons. Block 5: which copy-number '
     'caller and reference produced the evidence for each dataset. Blocks 6 and 7: the ATC '
     'dedifferentiated calls, where a mesenchymal-looking cell was accepted only on matching the '
     'patient\'s own epithelial clone. Block 8: the genes of the two panels behind the expression '
     'index. The per-patient, per-chromosome provenance records behind block 5 are in the backup '
     'workbook.',
     'Results 2; Fig. 2a; Supp. Fig. 3; Methods (Inferred malignant-cell assignment)', KEEP,
     [('Inferred copy number per patient', ('S4a', 0)),
      ('Basis of the call by dataset and tissue', ('S4b', 0)),
      ('False-positive rate in paratumour thyrocytes', ('S4c', 0)),
      ('Paratumour samples flagged for contamination', ('S4c', 1)),
      ('Copy-number caller and reference per dataset', ('S4e', 0)),
      ('ATC dedifferentiated calls: clone matching', ('S4e', 2)),
      ('ATC dedifferentiated calls: per sample', ('S4e', 3)),
      ('Expression-index gene panels', ('S4e', 4))]),

    ('S4b', KEEP, KEEP, KEEP, KEEP, [(None, ('S4d', 0))]),

    ('S5a', KEEP, KEEP, KEEP, KEEP, [(None, ('S5a', 0))]),

    ('S5b', 'External single-cell cohort after deduplication, and recovery and specificity of every state',
     'Block 1: the external cohort as analysed, by dataset and compartment, after removing the five '
     'GSE148673 libraries duplicated in the discovery atlas. Block 2: for every state and every '
     'source, the best AUROC against independently defined clusters of its parent compartment, the '
     'size of the best-matching cluster, and whether the state was recovered at AUROC >= 0.80. '
     'Block 3: specificity of that recovery - one-to-one assignment by the Hungarian algorithm and '
     'significance against 1,000 expression- and detection-matched random signatures - so that the '
     '87 states recovered by AUROC, the 53 passing one-to-one matching, the 70 passing the matched '
     'null and the 43 satisfying all three can each be read off.',
     'Results 2; Supp. Fig. 9; Methods (External state recovery and specificity)', KEEP,
     [('External cohort after deduplication', ('S5b', 0)),
      ('Recovery of every state, by source', ('S5b', 1)),
      ('Specificity of recovery', ('S5d', 0))]),

    ('S6', 'Malignant NMF meta-programmes, their names, and the gene-set matches behind each name',
     'Block 1: the seven recurrent meta-programmes, with the factors, samples, patients and datasets '
     'contributing to each, whether it meets the recurrence requirement, and its 50 most frequent '
     'genes. Block 2: the name adopted for each programme, the rule that produced it, the basis '
     'sentence, the runner-up set, how many published sets were tested, how many reached FDR < 0.05, '
     'how many also covered at least a quarter of the smaller gene list, and the coverage achieved. '
     'Block 3: the full hypergeometric test of all 50 genes of every programme against the 50 MSigDB '
     'hallmarks, the Gavish et al. pan-cancer meta-programmes and the five published sets scored '
     'elsewhere here, with overlap, coverage of each list, P and Benjamini-Hochberg FDR. A programme '
     'takes a published name only where coverage of the smaller list reaches 0.25; significance '
     'alone does not name a programme, and sets whose own name states a tissue or histotype are '
     'barred from naming. Programmes reaching no set at that coverage keep a descriptive name taken '
     'from their three most frequent genes. Block 4: how stable each name is across the five settings '
     'of the test - universe, FDR family, provenance filter, coverage bar and FDR cut-off - giving '
     'the settings tried, the distinct names seen, the modal name and its share, and the share of '
     'settings giving a descriptive rather than a published name; the coverage bar is the only one '
     'of the five that changes any name. Block 5: the programme-by-programme review the labels were '
     'set from, with the name the enrichment test alone produced beside the label used in the '
     'figures, the top 20 genes, the recurrence, and the reading behind each; three of the seven '
     'labels differ from the test\'s output, because a name is not inherited automatically from the '
     'leading hit. The full 1,764-row naming grid behind block 4 is in the backup workbook.',
     'Results 2; Fig. 2c; Methods (Per-sample meta-programmes and their names)', KEEP,
     [('The seven meta-programmes', ('S6a', 0)),
      ('Name adopted and the rule behind it', ('S6b', 0)),
      ('Hypergeometric test against every reference set', ('S6b', 1)),
      ('Stability of each name across the five settings', ('S6c', 1)),
      ('Programme-by-programme review the labels were set from', ('S6d', 0))]),

    ('S7a', KEEP, KEEP, KEEP, KEEP, [(None, ('S7a', 0))]),

    ('S7b', 'Malignant-state names, the evidence behind them, and the review they were set from',
     'Block 1: every one of the 16 malignant state names with the full justification behind it - the '
     'evidence class, the markers the signature contains, the score of each of the 12 reference '
     'programmes with its rank and FDR among the sixteen, and concordance with published '
     'programmes. Block 2: the state-by-state review the names were set from, with the name in use '
     'before this pass, the marker-based name, the top ten markers, the differentiation rank, and '
     'concordance against both the seven meta-programmes derived here and the published programme '
     'catalogue. A name is set from markers, reference-programme scores and published concordance '
     'together and is not inherited from the highest-ranking enrichment result; resemblance to a '
     'pan-cancer meta-programme distilled from other tumour types confirms neither lineage nor '
     'function. The candidate names considered and rejected are in the backup workbook.',
     KEEP, KEEP, [('Names and the evidence behind each', ('S7c', 0)),
                  ('State-by-state review', ('S7d', 0))]),
]

PLAN += [
    ('S8a', 'Gene lists of all signatures, the alternative patient-level marker lists, and the '
     'provenance of every reference gene set',
     'Block 1: the genes of every signature used anywhere in the paper - the 103 state signatures, '
     'the 32 population signatures and the 16 cell-restricted pathway signatures - with the order in '
     'which they were ranked. Block 2: the alternative patient-level (pseudobulk) marker list for '
     'each state, its overlap with the canonical list, how many canonical markers carry '
     'patient-level support, and the correlation between the two scores in TCGA; the analyses '
     'repeated under these lists are in Table S13. Block 3: the provenance of all 67 reference gene '
     'sets scored in bulk - the 50 MSigDB hallmarks as one entry and the 17 named sets - stating for '
     'each whether it is a published list, a published list modified here, or assembled here, with '
     'the published and retained gene counts and any exclusion. Only five of the 17 are published '
     'lists used unchanged.',
     'Results 2; Methods (Cellular state curation and marker derivation; Population and pathway '
     'signatures in bulk data)', KEEP,
     [('Signature gene lists', ('S8a', 0)),
      ('Alternative patient-level marker lists', ('S5c', 0)),
      ('Provenance of every reference gene set', ('S11d', 0))]),

    ('S8b', 'The 32-population layer: what each population is, how every TME state was assigned, '
     'and how stable the assignment is',
     'Block 1: the 32 TME populations, each with the markers a member state must carry, the '
     'markers it must not, the lineage exclusions applied, and the source of the definition - a '
     'published taxonomy where one defines the population, otherwise canonical lineage markers '
     'that no single taxonomy owns. Block 2: every TME state, its final population, and the two '
     'complementary lines of evidence - the population its markers best support, with the score '
     'of the final population, and the population its expression profile best matches, with the '
     'correlation of the final population, computed '
     'against leave-one-state-out centroids over the 2,000 most variable genes - with a note '
     'where the evidence was discordant or the state was moved on review. Blocks 3 and 4: '
     'stability, across 2,700 combinations of the annotation thresholds and under alternative '
     'assignments of the states the automated procedure left open. Two of the five thresholds '
     'were chosen after their effect could be seen, so these report the stability of the mapping '
     'rather than of the setting. The per-state audit verdicts, the cell and patient counts for '
     'the unconfirmed states, the leave-one-out centroid check and the full threshold grid are in '
     'the backup workbook; the per-state diagnostics are in the released analysis outputs.',
     'Results 3; Fig. 3a-e; Supp. Fig. 6; Methods (Microenvironmental population annotation)', KEEP,
     # Cut from eight subsections to three on 28 Dec 2026. The table had become an audit trail
     # rather than a table: eight subsections, with the marker lists and the literature reference
     # repeated on every one of the 87 state rows, both halves of every score difference, and a
     # centroid correlation given twice. What a reader needs is what each population is, what each
     # state was called and on what evidence, and how far either would move. The diagnostics that
     # came out are not lost: they stay in results/v5_states/, which the Data availability section
     # points to, and the per-state audit verdicts, the unconfirmed-state counts and the
     # leave-one-out centroid check go to the backup workbook like every other removal here.
     [('Population definitions', ('S8b', 2)),
      ('State assignments', ('S8b', 1)),
      ('Assignment stability across annotation thresholds', ('S8d', 2)),
      ('Population associations under alternative state assignments', ('S8c', 6))]),

    ('S9a', 'Association of atlas signatures with invasion in TCGA-THCA',
     'Block 1, the primary endpoint: every one of the 119 fine signatures and the 32 population '
     'signatures tested against pathological nodal status among patients with at least one '
     'documented examined node (n = 360, 207 pN1) - the analysis of Fig. 4a,b - with AUROC, the odds '
     'ratio per standard deviation of signature score, its 95% confidence interval, P and '
     'Benjamini-Hochberg FDR within each resolution. Forty-three of the 119 reach FDR < 0.05 (36 '
     'cellular states and seven cell-restricted pathways) and eight of the 32 populations. Block 2, '
     'the secondary endpoints: the same signatures against nodal status among all patients with a '
     'recorded pN0 (n = 414), any recorded extrathyroidal extension (n = 463) and pT4 as a proxy for '
     'gross extension (n = 463, 22 positive), each with the unadjusted model, the model adjusted for '
     'age, sex, purity, BRAF V600E and non-classical histology, the host-compartment-adjusted model '
     'and the stage-and-site model. Block 1 is the same set of fitted models that Fig. 4 plots.',
     'Results 4; Fig. 4a,b; Methods (Clinical endpoints and association model sensitivity analyses)',
     'scripts/bulk_association/population_invasion_association.py; v5_association/; scripts/bulk_association/state_invasion_association.py',
     [('Primary nodal endpoint (n = 360, 207 pN1)', primary_endpoint_block),
      ('Secondary endpoints: all-comers nodal, ETE and pT4', ('S9a', 0))]),

    ('S9b', KEEP, KEEP, KEEP, KEEP, [(None, ('S9b', 0)), (None, ('S9b', 1)), (None, ('S9b', 2))]),
]


PLAN += [
    ('S10a', 'External replication of the primary-endpoint nodal associations',
     'Block 1: each of the 43 signatures significant under the primary nodal endpoint (36 cellular '
     'states and seven cell-restricted pathways) evaluated in GSE60542 and GSE153659, with gene '
     'coverage, the AUROC in each cohort, the signed shift from 0.5 oriented by the TCGA direction, '
     'and whether the direction agrees. Blocks 2 and 3: the harmonised summary per cohort - mean '
     'signed shift with its patient-level bootstrap interval, the number of directionally '
     'concordant signatures, and the one-sided permutation P - and concordance by compartment. '
     'The mean signed shift is +0.137 and +0.143 in the two TCGA configurations but -0.076 in '
     'GSE60542 and -0.095 in GSE153659, with 10 of 43 and 7 of 43 signatures concordant. Blocks 4 '
     'and 5: the same shift by cohort under a patient-level bootstrap resampled jointly within '
     'patient, and the signed-shift tests.',
     'Results 4; Methods (External evaluation of nodal associations and molecular subtype)',
     'scripts/external_validation/replication_primary_endpoint.py; v5_replication_primary/',
     [('Per signature, per cohort', ('S10a', 0)),
      ('Harmonised summary per cohort', ('S10a', 1)),
      ('Concordance by compartment', ('S10a', 2)),
      ('Shift by cohort under a patient-level bootstrap', ('S15a', 0)),
      ('Signed-shift tests', ('S15a', 1))]),

    ('S10b', 'Statistical power of the external cohorts, discovery-selection bias, and cohort suitability',
     'Block 1: power to detect a mean signed shift at the size observed in TCGA, by simulation '
     'across true shifts of 0 to 0.25 with 500 simulations per effect size and the observed '
     'correlation structure preserved - 76% in GSE60542 and 65% in GSE153659 at the TCGA shift of '
     '+0.143, with 80% power requiring about +0.20. Blocks 2 and 3: concordance by stratum, and the '
     'cohorts\' own characteristics. Block 4: whether each cohort can in principle support a nodal '
     'association at all, given its platform, nodal annotation and sample size. Blocks 5 and 6: how '
     'much of the discovery effect is selection - the same estimands over all 103 states without '
     'selection, and a split-sample TCGA estimate over 200 outcome-stratified halves, giving the '
     'held-out shift and the optimism.',
     'Results 4; Methods (External evaluation of nodal associations and molecular subtype)', KEEP,
     [('Power by simulated effect size', ('S10c', 0)),
      ('Concordance by stratum', ('S10c', 1)),
      ('External cohort characteristics', ('S10c', 2)),
      ('Suitability of each external cohort', ('S10j', 0)),
      ('Unselected comparison over all 103 states', ('S15b', 0)),
      ('Split-sample optimism in TCGA', ('S15b', 1))]),

    ('S10c', 'Reconstruction, validation and external projection of the BRAF-RAS score',
     'Blocks 1-4: the reconstructed score projected into the external cohorts using fixed '
     'TCGA-derived genes, centroids and scoring, with gene coverage in each cohort, the state-subtype '
     'correlations it produces and their concordance across cohorts; absolute score magnitudes are '
     'not compared across platforms. Blocks 5-8: validation of the reconstruction against the '
     'published BRS in the 391 patients carrying both - the 71 retained genes, per-patient scores, '
     'Pearson and Spearman correlation, Lin\'s concordance coefficient, categorical agreement and '
     'Cohen\'s kappa, and sensitivity to gene-set size at 25, 50, 71, 100 and 200 genes with '
     'cross-fitted derivation.',
     'Results 5; Methods (Reconstruction and evaluation of the BRAF-RAS score)', KEEP,
     [('Projection into the external cohorts', ('S10d', 0)),
      ('Gene coverage by cohort', ('S10d', 1)),
      ('State-subtype correlations in the external cohorts', ('S10d', 2)),
      ('Concordance of those correlations across cohorts', ('S10d', 3)),
      ('Genes retained by the reconstruction', ('S10e', 0)),
      ('Per-patient published and reconstructed scores', ('S10e', 1)),
      ('Agreement with the published score', ('S10e', 2)),
      ('Sensitivity to gene-set size', ('S10e', 3))]),

    ('S10d', 'Attenuation of the nodal associations after adjustment for molecular subtype, and '
     'sensitivity to endpoint and covariate definition',
     'Blocks 1-4: every state in the base model and after adding the published BRS, fitted on '
     'identical complete cases (n = 279, 153 pN1), with the odds ratio per standard deviation, its '
     'interval, P, Benjamini-Hochberg FDR across all 103 states separately for each model, the '
     'variance inflation factor, and the relative attenuation; and the summary by compartment. Of '
     'the 20 states significant in the base model none remains significant after subtype adjustment, '
     'the median relative attenuation is 67.2% (patient bootstrap 95% CI 34.2-110.8%, 1,000 '
     'resamples) and the median odds ratio falls from 1.77 to 1.23. Test statistics are also '
     'recalculated varying the coefficient and the standard error independently, so that a loss of '
     'significance driven by precision can be told from one driven by effect size. Blocks 5-7: the '
     'same comparison under four nodal definitions crossed with four covariate sets - sixteen '
     'combinations - with patients and events as actually fitted, and the subtype association itself '
     'under the same sixteen, which is stable to stage and centre but weakens as nodal ascertainment '
     'tightens. No state reaches FDR < 0.05 after subtype adjustment in any combination.',
     'Results 5; Fig. 5d; Supp. Fig. 11; Methods (Subtype-adjusted associations and simulations; '
     'Clinical endpoints and association model sensitivity analyses)', KEEP,
     [('Base and subtype-adjusted models, every state', ('S10f', 0)),
      ('Summary by compartment', ('S10f', 1)),
      ('Coefficient and precision varied independently', ('S10f', 2)),
      ('Bootstrap summary of the attenuation', ('S10f', 3)),
      ('Every state under sixteen endpoint-by-covariate combinations', ('S15c', 0)),
      ('The sixteen combinations summarised', ('S15c', 1)),
      ('The subtype association under the same sixteen', ('S15c', 2))]),

    ('S10e', 'The relationship between nodal association and subtype correlation across states',
     'Blocks 1-4: the across-state relationship - each state\'s nodal log odds ratio against its '
     'correlation with molecular subtype - in all states and within each compartment, with the '
     'bootstrap interval over patients, and the null distributions it is read against. The '
     'relationship is -0.775 (95% CI -0.890 to -0.483) across all 103 states, -0.968 among malignant '
     'states and -0.576 among immune states. Blocks 5 and 6: the same statistic restricted to the 43 '
     'states specifically recovered in independent single-cell data after deduplication, which gives '
     '-0.770 (-0.893 to -0.491), and in all four configurations of endpoint and subtype measure. The '
     'deduplicated subset is the test that the relationship does not rest on states reproducing '
     'least well in independent data.',
     'Results 5; Fig. 5c; Methods (Subtype-adjusted associations and simulations)', KEEP,
     [('Across-state relationship by subset', ('S10g', 0)),
      ('Bootstrap over patients', ('S10g', 1)),
      ('Decomposition', ('S10g', 2)),
      ('Null distribution', ('S10g', 3)),
      ('Restricted to the deduplicated recovered states', ('S15d', 0)),
      ('All four endpoint and subtype configurations', ('S15d', 1))]),

    ('S10f', 'Alternative explanations for the across-state relationship, and simulation under a '
     'subtype-only model',
     'Blocks 1 and 2: the across-state relationship recomputed under controls for the obvious '
     'alternatives - the subtype score rebuilt after removing every gene of the 103 state signatures '
     'and after removing each compartment\'s genes separately, expression- and co-expression-matched '
     'random signatures, and alternative transcriptional axes built from the published TDS and the '
     'leading expression principal components - each as a distribution of 300 values against which '
     'the observed statistic is read. Blocks 3 and 4: nodal status simulated from a model containing '
     'the published BRS and clinical covariates but no cellular signature, with the observed '
     'expression profiles, signature scores and covariates retained, and the whole association and '
     'adjustment analysis repeated in 1,000 such datasets; the observed across-state correlation, '
     'the counts significant before and after adjustment, the median and maximum absolute log odds '
     'ratios, the median attenuation, the maximum residual log odds ratio and the minimum adjusted P '
     'are each compared with their simulated distributions.',
     'Results 5; Methods (Subtype-adjusted associations and simulations)', KEEP,
     [('Gene-overlap and alternative-axis controls', ('S10h', 0)),
      ('Matched random signatures', ('S10h', 1)),
      ('Observed against the subtype-only simulation', ('S10i', 0)),
      ('The 1,000 simulated datasets', ('S10i', 1))]),
]

PLAN += [
    ('S11a', 'Modules of correlated transcriptional programmes, and how the number of modules was chosen',
     'Blocks 1 and 2: the selected partition - the module each of the 103 states belongs to, module '
     'sizes, compartment composition, within-module correlation and each module\'s correlation with '
     'molecular subtype. Two modules were selected: one of 64 states and one of 39. Blocks 3 and 4: '
     'the selection itself, for k = 2 to 12 - silhouette width on the correlation distance, the '
     'adjusted Rand index and clusterwise Jaccard index over 1,000 patient-level bootstrap '
     'resamples, the proportion of state pairs with ambiguous co-assignment, and the same silhouette '
     'ordering under complete and Ward linkage. A partition had to reach a minimum clusterwise '
     'Jaccard of 0.75, a median adjusted Rand index of 0.70 and a minimum module size of three '
     'states; among those, the highest silhouette width was taken, favouring the smaller partition '
     'where the difference was below 0.01. Molecular subtype entered no selection criterion.',
     'Results 6; Fig. 6a,b,e; Methods (Stability of multicellular transcriptional modules)', KEEP,
     [('Selected partition and module summary', ('S11a', 0)),
      ('Module membership of every state', ('S11a', 1)),
      ('Selection statistics for k = 2 to 12', ('S11c', 0)),
      ('Silhouette ordering under other linkages', ('S11c', 1))]),

    ('S11b', KEEP, KEEP, KEEP, KEEP, [(None, ('S11b', 0))]),

    ('S12a', 'Classification of every state in bulk fine-needle aspirates, and its stability under resampling',
     'Blocks 1-3: every one of the 103 states against the four sequential criteria - gene detection, '
     'transcriptional coordination in tissue and in aspirates, independence from the technical '
     'background axis and independence from blood admixture - with the measured values behind each, '
     'the final readout, and the count failing and remaining at each step. Two states failed '
     'detection, 16 coordination, 21 the technical axis and seven the blood axis, leaving 57. '
     'Block 4: stability of the technical-axis criterion under 1,000 bootstrap resamples of the 20 '
     'aspirates, recalculating the axis within each resample, giving each state\'s pass frequency '
     'against its outcome in the original cohort; 79 states pass and 24 fail in the original cohort, '
     'and 44 pass in between 20% and 80% of resamples and are therefore classified as unstable.',
     'Results 8; Fig. 7a; Supp. Fig. 12a,c; Methods (Measurability of cellular signatures in bulk FNAs)',
     KEEP,
     [('Every state against the four criteria', ('S12a', 0)),
      ('Count failing and remaining at each step', ('S12a', 1)),
      ('Sensitivity to the background-axis threshold', ('S12a', 2)),
      ('Bootstrap stability of the technical-axis criterion', ('S12b', 0))]),

    ('S12b', KEEP, KEEP, KEEP, KEEP,
     [(None, ('S12c', 0)), (None, ('S12c', 1)), (None, ('S12c', 2))]),

    ('S12c', 'Lesion discrimination in aspirates, and gene-level retention per signature',
     'Block 1: the composite malignant scores against benign nodules in the 14 aspirates with '
     'confirmed sampling of the target lesion (eight cancers, six benign), for all 16 malignant '
     'signatures and for the 12 retained in aspirates, with exact permutation P. These comparisons '
     'are exploratory: signature measurability and lesion discrimination were assessed in the same '
     'cohort. Block 2: per signature, how many of its measured genes were detected in aspirates, how '
     'many were also co-expressed with the rest of the signature above the 95th percentile of 1,000 '
     'random genes, and how many met both and were therefore retained. Block 2 counts the per-gene '
     'rows rather than listing them; those 2,710 rows are in the backup workbook.',
     'Results 8; Fig. 7c; Methods (Measurability of cellular signatures in bulk FNAs)', KEEP,
     [('Composite lesion discrimination', ('S12d', 0)),
      ('Gene-level retention per signature', ('S12d', 1, gene_retention_summary))]),

    ('S12d', KEEP, KEEP, KEEP, KEEP, [(None, ('S12e', 0))]),

    ('S13', KEEP, KEEP, KEEP, KEEP,
     [(None, ('S13', 0)), (None, ('S13', 1)), (None, ('S13', 2)), (None, ('S13', 3)),
      (None, ('S13', 4))]),

    ('S14', 'Sample provenance, and the confirmed duplicate libraries',
     'Block 1: the library pairs confirmed as duplicates - five GSE148673 libraries sharing '
     'cell barcodes and near-identical pseudobulk profiles with five GSE193581 libraries - with the '
     'barcode overlap, its Jaccard index, the overlap expected by chance and the ratio. These were '
     'retained in the discovery atlas and removed from the external evaluation cohort. Block 2: '
     'series-matrix and SOFT provenance for all 17 single-cell datasets, checked field by field '
     'against the annotation used here. Block 3: the external cell counts before and after '
     'deduplication, by compartment. Every one of the 139 libraries was screened; the full pairwise '
     'screening records are in the backup workbook.',
     'Methods (Dataset provenance and identification of overlapping libraries)', KEEP,
     [('Confirmed duplicate libraries', ('S14', 0)),
      ('Provenance of all 17 datasets', ('S14', 2)),
      ('External cell counts before and after deduplication', ('S14', 3))]),

    ('S15a', 'The predictive model ladder',
     'Five models: clinical covariates alone; plus BRAF V600E mutation status; plus the subtype '
     'score; plus the 103 state signatures; and plus both. Ridge-penalised logistic regression above '
     'ten predictors. The penalty is tuned within each training set, and the expression principal '
     'components are fitted on the training patients and applied to those held out, with the inner '
     'tuning split grouped on patient so that bootstrap duplicates cannot straddle a fold. Gene '
     'standardisation for the signature scores, and the imputation medians behind blocks 1-3, are '
     'computed once over the whole analysis population; neither uses the endpoint. '
     'Blocks 1-3, cross-validated estimates (5-fold, 10 repeats): AUROC, log loss and calibration '
     'per model; increments computed within each repeat; and in-sample McFadden pseudo-R-squared, '
     'flagged as in-sample for the high-dimensional models. Blocks 4-7, out-of-bag estimates, which '
     'are what the figure and the text report: every rung with its out-of-bag AUROC over 400 patient '
     'resamples; each increment with a 95% interval, the fraction of resamples improving and a '
     'two-sided P; the cross-validation repeat spread for comparison; and the ridge penalty selected '
     'across resamples. Every rung is fitted on the identical resamples, so each increment is a '
     'within-resample difference. The repeat spread describes how the fixed data were partitioned '
     'and is not a confidence interval. Only the subtype score qualifies, at +0.061 (95% CI +0.004 '
     'to +0.110); adding the 103 state signatures over subtype gives +0.019 (95% CI -0.061 to +0.089, '
     'P = 0.60), not distinguishable from zero. Increments are differences; a ratio of two AUROC '
     'differences is not a ratio of information content. The superseded run that tuned the penalty '
     'once on all 279 patients is in the backup workbook.',
     'Results 7; Fig. 6d; Methods (Incremental discrimination of pathological nodal status)', KEEP,
     [('Cross-validated performance per model', ('S15e', 0)),
      ('Cross-validated increments', ('S15e', 1)),
      ('In-sample McFadden pseudo-R-squared', ('S15e', 2)),
      ('Out-of-bag AUROC per rung', ('S15e', 3)),
      ('Out-of-bag increments', ('S15e', 4)),
      ('Cross-validation repeat spread', ('S15e', 5)),
      ('Ridge penalty selected across resamples', ('S15e', 6))]),

    ('S15b', KEEP, KEEP, KEEP, KEEP,
     [(None, ('S15f', i)) for i in range(7)]),
]


def resolve(spec, full):
    """A block spec -> (frame, origin label).  Either a callable, or (tab, index[, transform])."""
    if callable(spec):
        return spec(), 'rebuilt from the fitted models'
    tab, idx = spec[0], spec[1]
    frame = full[f'Table {tab}'][1][idx]
    if len(spec) > 2:
        return spec[2](frame), f'{tab} block {idx + 1}, summarised'
    return frame, f'{tab} block {idx + 1}'


def main():
    # This stage rewrites the workbook it reads, so it must never read its own output: without the
    # rebuild, a second run would see 30 tabs, fail to find Table S1a, and overwrite the backup with
    # the consolidated file.  build_full_workbook rebuilds the full 58-tab workbook (and runs build_atlas_and_discovery_tables for its half).
    if '--no-base' not in sys.argv:
        print('rebuilding the full workbook (build_full_workbook -> build_atlas_and_discovery_tables) ...')
        r = subprocess.run([sys.executable, f'{ROOT}/scripts/supplementary_tables/build_full_workbook.py'],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f'build_full_workbook failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')
    if not os.path.exists(XLSX):
        sys.exit(f'{XLSX} not found; run build_full_workbook.py first')
    full = read_workbook(XLSX)
    if 'Table S1a' not in full:
        sys.exit('the workbook on disk is already consolidated; re-run without --no-base')
    if len(full) != 57:
        print(f'  note: the build has {len(full)} tabs, not the expected 57')

    os.makedirs(BACKUP, exist_ok=True)
    shutil.copy2(XLSX, f'{BACKUP}/Supplementary_Tables_58tab.xlsx')
    print(f'backed up the full build -> backup/Supplementary_Tables_58tab.xlsx ({len(full)} tabs)')

    built, used, mapping = [], set(), []
    for num, title, legend, cited, source, specs in PLAN:
        first = specs[0][1]
        base = full[f'Table {first[0] if not callable(first) else "S9a"}'][0]
        t = base['title'] if title is KEEP else title
        lg = base['legend'] if legend is KEEP else legend
        ct = base['cited'] if cited is KEEP else cited
        sr = base['source'] if source is KEEP else source
        blocks = []
        for cap, spec in specs:
            frame, origin = resolve(spec, full)
            blocks.append((cap, frame, origin))
            if callable(spec):
                mapping.append(('(rebuilt)', 'new block', f'Table {num}',
                                cap or 'whole table', 'added'))
            else:
                used.add(f'Table {spec[0]}')
                mapping.append((f'Table {spec[0]}', f'block {spec[1] + 1}', f'Table {num}',
                                cap or 'whole table',
                                'summarised' if len(spec) > 2 else 'kept'))
        built.append((num, t, lg, ct, sr, blocks))
        print(f'  Table {num:<5s} {len(blocks)} block(s), {sum(len(b) for _, b, _ in blocks):>6d} rows'
              f'   {t[:52]}')

    removed = sorted(set(full) - used,
                     key=lambda s: (int(re.sub(r'\D', '', s)), s))
    for tab in removed:
        mapping.append((tab, 'whole table', '-', full[tab][0]['title'], 'backup only'))
    # blocks of a kept tab that were not carried over
    for tab, (meta, frames) in full.items():
        if tab not in used:
            continue
        kept_idx = {int(m.split()[-1]) - 1 for t, m, *_ in mapping if t == tab and m.startswith('block')}
        for i in range(len(frames)):
            if i not in kept_idx:
                mapping.append((tab, f'block {i + 1}', '-', f'{len(frames[i])} rows', 'backup only'))

    MAP = pd.DataFrame(mapping, columns=['from_tab', 'from_block', 'to_tab', 'content', 'outcome'])
    MAP.to_csv(f'{BACKUP}/consolidation_map.tsv', sep='\t', index=False)
    print(f'\nremoved {len(removed)} tabs entirely: {", ".join(t.replace("Table ", "") for t in removed)}')

    shutil.rmtree(TSV, ignore_errors=True)
    os.makedirs(TSV, exist_ok=True)
    contents = []
    with pd.ExcelWriter(XLSX, engine='openpyxl') as xl:
        pd.DataFrame().to_excel(xl, sheet_name='Contents', index=False)
        for num, title, legend, cited, source, blocks in built:
            tab = f'Table {num}'
            head = [f'Supplementary {tab} | {title}', legend, f'First cited: {cited}',
                    f'Source: {source}', '']
            pd.DataFrame([[h] for h in head]).to_excel(xl, sheet_name=tab, index=False, header=False)
            r0 = len(head)
            for i, (cap, frame, _origin) in enumerate(blocks):
                if cap is not None and len(blocks) > 1:
                    pd.DataFrame([[f'Block {i + 1} | {cap}']]).to_excel(
                        xl, sheet_name=tab, index=False, header=False, startrow=r0)
                    r0 += 1
                frame.to_excel(xl, sheet_name=tab, index=False, startrow=r0)
                r0 += len(frame) + 2
                fn = f'{tab.replace(" ", "_")}{"" if len(blocks) == 1 else f"_{i + 1}"}.tsv'
                frame.to_csv(f'{TSV}/{fn}', sep='\t', index=False)
            contents.append((tab, title, len(blocks), cited, source))
        ws = xl.book['Contents']
        ws.cell(1, 1, 'Supplementary Tables')
        ws.cell(2, 1, 'One tab per table. Each tab opens with its title, legend, first citation and '
                      'source, then its blocks, each headed "Block n | what it holds". The same '
                      'tables are in tsv/. Numerical values underlying the figure panels are in the '
                      'separate Source Data workbook, not here.')
        for j, h in enumerate(['Tab', 'Title', 'Blocks', 'First cited', 'Source'], start=1):
            ws.cell(4, j, h)
        for i, row in enumerate(contents, start=5):
            for j, v in enumerate(row, start=1):
                ws.cell(i, j, v)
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

    # the removed material, as one backup workbook
    with pd.ExcelWriter(f'{BACKUP}/Audit_tables_removed.xlsx', engine='openpyxl') as xl:
        MAP.to_excel(xl, sheet_name='Map', index=False)
        for tab in removed:
            meta, frames = full[tab]
            sheet = tab.replace('Table ', '')
            pd.DataFrame([[f'{tab} | {meta["title"]}'], [meta['legend']],
                          ['Removed from the submitted workbook; kept here for the record.'], ['']]
                         ).to_excel(xl, sheet_name=sheet, index=False, header=False)
            r0 = 4
            for f in frames:
                f.to_excel(xl, sheet_name=sheet, index=False, startrow=r0)
                r0 += len(f) + 2
    # A pristine copy of the consolidated workbook, before the editorial pass touches it.
    # editorial_pass.py ALWAYS reads this copy, never the live file, so that stage stays
    # idempotent: re-running it cannot read its own output and compound its own renames.
    shutil.copy2(XLSX, f'{BACKUP}/Supplementary_Tables_preeditorial.xlsx')
    print(f'wrote {BACKUP}/Supplementary_Tables_preeditorial.xlsx (input for source_data_workbook)')

    print(f'wrote {XLSX} ({len(built)} tables)')
    print(f'wrote {BACKUP}/Audit_tables_removed.xlsx ({len(removed)} tabs)')


if __name__ == '__main__':
    main()
