"""Every hard-coded selection, threshold, override and curated dictionary in the pipeline.

A reader should be able to find each place where a human chose
something, see what the choice was, what supports it, whether it was made before or after anyone
could see how it affected a result, and whether a more objective rule exists.

The inventory is written here rather than scraped, because what matters about each entry - its
rationale and its provenance in time - is not in the source. Every code location is checked against
the file when this runs, so an entry cannot silently drift from the line it describes.

Provenance in time, as far as the record allows:
  a-priori    fixed from the literature or from a convention before any downstream result existed
  data-driven the value is computed, not chosen
  post-hoc    chosen or changed after a downstream result was visible; every one of these is named
  unrecoverable  the record does not say; treated as post-hoc in the risk column

Output: results/v5_provenance/table_decision_inventory.tsv
"""
import os, sys
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_provenance'

# location, decision, rationale, provenance, affects_conclusions, objective_alternative
D = [
 # ---------------------------------------------------------------- state discovery
 ('scripts/atlas_construction/derive_cell_states.py', 'recurrent', 'A state must recur in >= 3 patients with >= 20 cells and '
  '>= 2 datasets with >= 20 cells.',
  'The project-wide recurrence rule. Fixed once and applied to states, meta-programmes and the '
  'population abundance test alike.', 'a-priori', 'yes - it sets which states exist',
  'None better. The thresholds are conventional; the rule is applied uniformly and never relaxed.'),
 ('scripts/atlas_construction/derive_cell_states.py', "R['tier']", 'Tiers: low-quality (genes < 0.6x, ambient-dominated, or '
  'ribosome > 2x with genes < 0.8x of the compartment), robust, provisional (robust but > 60% of '
  'cells from one dataset or patient).',
  'Quality thresholds relative to each compartment rather than absolute, so a compartment with '
  'intrinsically low complexity is not penalised.', 'a-priori',
  'yes - only robust and provisional states enter the population layer',
  'A model-based outlier criterion would remove the three constants, at the cost of a rule no '
  'reader could check by eye.'),
 ('scripts/atlas_construction/derive_cell_states.py', 'robust programmes', 'An NMF programme is kept if it shares >= 35 of '
  'its top 50 genes with a programme at another k in the same sample, and >= 10 with a programme '
  'of a different sample; meta-programmes are seeded greedily and need >= 3 member programmes.',
  'The procedure of Gavish et al. 2023, with their thresholds.', 'a-priori',
  'yes - it sets which meta-programmes exist',
  'None; these are the published values and changing them would depart from the method cited.'),
 ('results/v3_states/annotation/state_curation.tsv', 'relineage',
  'Five states excluded as doublet-like and one relineaged, each with a numeric reason recorded in '
  'the file (e.g. Endothelial_15: 2.2x compartment genes, 81% expressing mural markers).',
  'Applied by scripts/state_annotation/apply_state_curation.py after the systematic audit in state_quality_audit.', 'post-hoc',
  'yes - it sets the 103 states', 'The flags are computed in state_quality_audit; the decision to act on a flag '
  'is manual. Each reason is numeric and in the file, so a reader can disagree with a specific call.'),
 # ---------------------------------------------------------------- signatures
 ('scripts/state_annotation/export_state_signatures.py', 'CM.loc[x, comp] >= 1.5 * other[x]',
  'A pathway gene is cell-restricted if its mean in the home compartment is >= 1.5x the next '
  'highest compartment and > 0.05.',
  'A stated margin, applied to all 16 sets alike.', 'a-priori',
  'no - the restricted sets are a secondary resolution',
  'A test rather than a ratio would give a p value per gene, but with 11 compartments and one mean '
  'per compartment the test would be underpowered.'),
 ('scripts/state_annotation/export_state_signatures.py', "p == 'TLS chemokines (12)'",
  'The TLS chemokine set is exempt from the restriction rule and keeps all 12 genes.',
  'The set is defined as a 12-chemokine panel; restricting it would no longer be that panel.',
  'a-priori', 'no', 'None; the exemption is stated in the Methods and the set is unchanged.'),
 ('scripts/state_annotation/export_state_signatures.py', 'host compartment override',
  'Myeloid_14 (pDC) and Myeloid_29 (mast) are scored against the myeloid compartment rather than '
  'their own.', 'Both are myeloid-lineage states that the compartment labels separate; without the '
  'override each would be compared against a compartment of one state.', 'a-priori', 'no',
  'None; printed at run time so it is visible in the log.'),
 ('scripts/bulk_association/partial_emt_cell_of_origin.py', 'MARGIN = 1.5', 'Same 1.5x margin for assigning a p-EMT gene to a '
  'compartment; otherwise the gene is SHARED.', 'Consistency with export_state_signatures.', 'a-priori', 'no',
  'None beyond the above.'),
 ('scripts/data_preparation/puram_pemt_signature.py', 'TOP_N = 30',
  "The p-EMT set is the top 30 genes of Puram et al. Table S7.", "The authors' own definition of "
  'the scoring signature. It replaced an undocumented 27-gene subset found in the gene-set audit.',
  'a-priori', 'no - r = 0.96 with the set it replaced', 'None; this is the published definition.'),
 ('results/v5_provenance/table_gene_set_provenance.tsv', 'ad hoc',
  'Ten of the 17 curated sets are marker panels assembled for this study with no published source. '
  'Eight were withdrawn; four are retained and scored.',
  'The retention rule, stated in the Methods: a panel is scored only where its name states what its '
  'genes are. Table S11d gives the provenance of all 18 entries.', 'post-hoc',
  'yes - the withdrawal changed counts throughout (123 -> 119 signatures)',
  'The rule is as objective as a naming rule can be; the alternative is to drop all ten.'),
 # ---------------------------------------------------------------- population layer
 ('scripts/state_annotation/population_layer.py', 'POP_PRIOR',
  'The 87 states were assigned to 32 populations by hand, guided by published taxonomies.',
  'This is a manual curation and is now labelled as the prior, not as a result.', 'a-priori',
  'yes - every population-level result rests on it',
  'Now in place: population_assignment_audit tests every entry against marker and profile evidence and freeze_population_mapping freezes the '
  'outcome, so the prior is audited rather than trusted.'),
 ('scripts/state_annotation/population_layer.py', 'CD40LG added 25 Dec 2026',
  'Four published markers added to three population panels on 25 Dec 2026: CD40LG to CD4 helper T, '
  'LILRA4 to dendritic cells, COL4A1 and INSR to angiogenic and tip endothelium.',
  'Each panel failed to describe its own population. CXCL13 alone is detected in 3% of TNK_12 and '
  'is in fact highest in the CD8 exhausted population; no state of the dendritic-cell population '
  'carries a dendritic marker if LILRA4 is absent, because Myeloid_14 is a pDC; ESM1 reaches only '
  '10-55% of cells across the four tip states while COL4A1 reaches 97-99%. All four are published '
  'markers of the population they were added to.', 'post-hoc',
  'no - display only; no state was regrouped and no number depends on a panel',
  'The rule now enforced is objective and checked in the numerical audit: every state must express '
  'at least one marker of its own population in at least 25% of its cells. All 87 now do.'),
 ('scripts/state_annotation/population_assignment_audit.py', 'REF',
  'The positive and contradictory marker list for each of the 32 populations.',
  'Drawn from the published taxonomy named per entry and restricted to the 279-gene annotation '
  'panel, which was fixed before this audit. It is itself a curated input and is published in '
  'table_population_marker_reference.tsv so a reader can disagree with a specific gene.',
  'a-priori', 'yes - it decides four reassignments',
  'No fully objective alternative exists: naming a population requires a reference for what that '
  'name means. The profile test is independent of it, and both must agree before a state moves.'),
 ('scripts/state_annotation/population_assignment_audit.py', 'DETECT_MIN = 0.25',
  'A marker counts as expressed in a state at 25% of its cells.',
  'The same threshold state_nomenclature_evidence already used for subtype naming.', 'a-priori', 'no - it sets a flag, '
  'not an assignment', 'None; any threshold here is a convention.'),
 ('scripts/state_annotation/population_assignment_audit.py', 'HARD_MIN = 0.50',
  'A categorical lineage exclusion (CD3 for NK and ILC, CD8B/CD4/FOXP3 for gamma-delta T, MS4A1 '
  'for plasma cells) fires only when the gene is in the majority of the state cells.',
  'At 25% the rule fired on TNK_25, which carries CD3E in 26.5% of cells against 54-89% in states '
  'that are certainly T cells. unresolved_state_evidence tested whether that transcript is ambient and it is not: it '
  'stands 19-fold above the 1.4% ambient floor of non-T cells from the same patients, does not '
  'track decontX (rho -0.08), and co-occurs with CD3D at 2.25x independence, so it is concentrated '
  'in a minority subset (17.4% of cells carry >= 2 CD3/TRAC genes). The majority rule is still the '
  'biological statement the exclusion is meant to make - a minority of T cells in the cluster '
  'should not relabel it - but the stated reason was wrong and is corrected here.', 'post-hoc',
  'yes - at 0.25 it would move TNK_25 out of the ILC population',
  'A relative rule (CD3 against the compartment distribution) would be better and is the obvious '
  'next refinement; population_assignment_sensitivity reports what the assignment does at 0.25, 0.35, 0.50, 0.65 and 0.80. '
  'UNRESOLVED.'),
 ('scripts/state_annotation/population_assignment_audit.py', 'SUPPORT_MIN = 0.95',
  'A profile preference counts only if it survives 95% of 1000 gene bootstraps.',
  'Added after the unbootstrapped rule proposed moving Stroma_8 on a correlation difference of '
  '0.0006. The bootstrap measures whether an ordering is real; 95% is the conventional level.',
  'post-hoc', 'yes - it blocks one move (Stroma_8)',
  'None; this replaced a rule with no uncertainty measure at all. Note that support measures '
  'consistency, not magnitude: Myeloid_7 moved on a difference of 0.01 with support 1.00. '
  'UNRESOLVED.'),
 ('scripts/state_annotation/freeze_population_mapping.py', "verdict == 'REASSIGN'",
  'A state moves only when the marker test and the profile test name the same alternative; the '
  'mapping is iterated to a fixed point.',
  'The most conservative rule that still acts: either test alone would move more states.',
  'a-priori', 'yes - 5 of 87 states moved',
  'None obvious. The fixed-point loop removes any dependence on the order of the moves.'),
 # ---------------------------------------------------------------- naming
 ('scripts/state_annotation/state_nomenclature_evidence.py', 'OVERRIDE',
  'Six of 18 subtype-name verdicts were overridden by hand, each with a reason in '
  'table_nomenclature_evidence.tsv.',
  'Two retained against a failed test (each failed only against a sibling of the same identity), '
  'four dropped against a passed test (each passed on markers that do not define the subtype).',
  'post-hoc', 'no - names only, no number depends on them',
  'The test is automatic and the overrides are listed individually; a reader can reverse any one.'),
 ('scripts/state_annotation/malignant_state_names.py', 'NAME',
  'The 16 malignant state names and the 7 meta-programme labels, each with an evidence class and '
  'a written basis.',
  'Set by the curator on 26 Dec 2026 from the state-by-state and programme-by-programme reviews '
  '(malignant_name_evidence, metaprogramme_name_evidence; Supplementary Tables S7d, S6d). A name integrates marker-gene content, the '
  'reference-programme scores and published concordance, and is not inherited automatically from '
  'the top-ranked enrichment result - the leading hit is repeatedly matched on genes that are not '
  'that set\'s namesake biology (M12 against hallmark complement; MP4 against IL-2/STAT5). Six of '
  'the sixteen rest on markers and concordance with no scored gene set and are flagged as such.',
  'post-hoc', 'no - the state identifiers, signatures and every downstream number are unchanged '
  'by the names',
  'The equivalent of population_assignment_audit for malignant states does not exist: there is no automatic test behind '
  'the names. Every name is reproduced with its full basis and evidence class in Supplementary '
  'Table S7c and with the candidates considered and rejected in S7d, so a reader can substitute '
  'another without any number changing. UNRESOLVED: the remaining layer of names without a '
  'test.'),
 ('scripts/state_annotation/metaprogramme_naming.py', 'COVER_MIN = 0.25',
  'A meta-programme is named for a published set only if the overlap covers >= 25% of the smaller '
  'of the two gene lists; otherwise it keeps a descriptive three-gene name.',
  'Significance alone names badly: a 196-gene hallmark set reached FDR < 0.05 on 7 of 50 genes and '
  'would have named MP4 "IL-2/STAT5 signalling". Taking the smaller set makes the measure '
  'symmetric.', 'post-hoc',
  'no number - but it changes three of the seven names, two of them to descriptive',
  'Any coverage threshold is a convention. The whole enrichment table is published so a reader can '
  'apply their own.'),
 ('scripts/state_annotation/metaprogramme_naming.py', 'TISSUE_NAMED',
  'A published set whose name states a tissue or histotype cannot name a programme.',
  'Overlap says a programme resembles a set; it does not establish a cell of origin. Without this, '
  'MP6 could have been named for the Gavish astrocyte programme.', 'a-priori',
  'no', 'None; the excluded names are listed in the source.'),
 # ---------------------------------------------------------------- analysis thresholds
 ('scripts/bulk_association/subtype_attenuation.py', 'MIN_LOGOR = 0.10',
  'An attenuation ratio is reported only where the unadjusted |log OR| exceeds 0.10 (OR ~ 1.105).',
  'Below this a ratio of two small numbers is not interpretable. Used identically in number_reconciliation, '
  'malignant_call_provenance, pseudobulk_signature_sensitivity, nodal_ascertainment and across_state_bootstrap.', 'a-priori', 'no - it sets which ratios are shown',
  'None; the raw ORs are in the tables either way.'),
 ('scripts/data_preparation/sample_provenance.py', 'JACCARD_FLAG = 0.30',
  'Sample pairs above 0.30 barcode Jaccard are inspected by hand for duplication.',
  'A screening threshold, deliberately loose; every flagged pair is listed.', 'a-priori', 'no',
  'None; it only decides what a human looks at.'),
 ('scripts/bulk_association/coordinated_programmes.py', 'NMOD = 2',
  'Two co-variation modules.',
  'Selected in module_count_selection by silhouette and patient bootstrap, with the subtype score deliberately '
  'excluded from the criterion. It replaced an earlier choice of four.', 'data-driven',
  'yes - the Discussion still carries the four-module reading in places',
  'Already the objective version; module_count_selection is the selection.'),
 ('scripts/bulk_association/module_count_selection.py', 'MIN_JACCARD',
  'Stability floors of 0.75 Jaccard, 0.70 ARI and 3 states per module.',
  "Hennig's conventional 0.75 for a stable cluster; 0.70 ARI for the partition; a module of one or "
  'two states is not a programme.', 'a-priori', 'yes - they choose k = 2',
  'The full k-by-criterion table is published, so a reader can read off another k.'),
 ('scripts/state_annotation/malignant_state_characterisation.py', 'PROG = {',
  'Which reference programmes are scored per patient and state: 12 - the published thyroid '
  'differentiation score, Reactome thyroxine biosynthesis and the Puram et al. partial-EMT '
  'signature, plus 9 of the 50 MSigDB hallmark sets (E2F targets, G2-M checkpoint, interferon-'
  'gamma response, TNF/NF-kB, hypoxia, unfolded protein response, mTORC1, glycolysis, oxidative '
  'phosphorylation).',
  'The three published sets are the thyroid and EMT axes the manuscript asks about directly. The '
  'nine hallmarks are a CURATED subset of the 50, covering four axes - proliferation, immune '
  'signalling, stress and metabolism. No rule selects these nine, a different nine would give '
  'different columns, and the remaining 41 are not scored per state. The project holds no record '
  'declaring the nine in advance, so this is logged as post-hoc rather than claimed a-priori. '
  'The set reached 12 by REMOVAL: it also held the hand-assembled "KRT19/FN1 invasive epithelium" '
  'and "MHC-II antigen presentation" panels, withdrawn in the gene-set provenance audit under the '
  'rule that only a set whose gene list a publication or database defines is scored (Table S11d) '
  '- a provenance rule applied without reference to any result, but applied after the states had '
  'been scored. It is partly offset by the concordance analysis, which tests every state '
  'signature against all 96 published sets including all 50 hallmarks (Table S7d), so no state '
  'is characterised only through these twelve.', 'post-hoc',
  'yes - two state names (M1 oxidative metabolism, M2 ER stress) rest on programmes that are in '
  'the set only because it was curated this way',
  'Scoring all 50 hallmarks per state and reporting those significant after correction would '
  'remove the curation, at the cost of 50 columns and a much larger testing family. UNRESOLVED.'),
 ('scripts/figures/figure_2_malignant_states.py', 'PANEL = [',
  'Fig. 2e shows all 12 scored programmes rather than a subset.',
  'Until 26 Dec 2026 the panel showed 7 of the 12, a hand-picked subset whose own code comment '
  'said eight and gave no rule, and which omitted oxidative phosphorylation and the unfolded '
  'protein response - the only evidence for the names of M1 and M2. Showing all 12 deletes that '
  'second, figure-level selection: the column set of Fig. 2e is now exactly the programme set of '
  'the analysis, with nothing chosen for the figure.', 'post-hoc',
  'no - the scores themselves are unchanged and all 12 were already in Supplementary Table S7c',
  'None at this level; the remaining curation is in PROG above, not in the figure.'),
 ('scripts/figures/figure_2_malignant_states.py', 'VCLIP = 0.6',
  'The Fig. 2e colour scale saturates at +/- 0.6 instead of at the observed maximum of 1.97.',
  'On the full range the cycling state sets the scale and every other cell washes out, including '
  'the +0.19 and +0.16 scores that are the only evidence for the names of M1 and M2. 3 of the 192 '
  'cells exceed 0.6 and each prints its value, so the clip hides nothing.', 'post-hoc',
  'no - the unclipped values are in the Source Data and in Supplementary Table S7c',
  'None; the clip is stated in the legend and the clipped cells are labelled.'),
 ('scripts/figures/figure_3_tme.py', 'MIN_CELLS = 50',
  'A patient enters a compartment comparison at >= 50 cells of that compartment.',
  'Higher than the 20-cell state minimum because the quantity is a proportion within the '
  'compartment.', 'a-priori', 'yes - it sets the paired n for every population',
  'None; the count per tissue is reported in the legend.'),
 ('scripts/figures/figure_3_tme.py', 'N_PANEL = 4',
  'Fig. 3c-f shows four of the populations that survive correction.',
  'Four is what fits the row at 180 mm. Which four is now computed - the largest absolute log2 '
  'fold change among those surviving - where it used to be a hand-written list that the legend '
  'described incorrectly.', 'a-priori',
  'no - all 32 are in Supplementary Fig. 8 on the same axes',
  'Already objective for the choice of which; the count is a layout constraint.'),
 ('scripts/figures/figure_1_atlas.py', 'RARE_N = 5000',
  'Every cell of a compartment with < 5000 cells is drawn; larger compartments are subsampled.',
  'A uniform subsample would make mast cells (828 cells) invisible. Display only.', 'a-priori',
  'no', 'None; it changes no number.'),
 # ---------------------------------------------------------------- cohorts
 ('scripts/data_preparation/dataset_census.py', 'GSE34289',
  'Excluded: the Afirma array was deposited with all but ~172 genes masked.',
  'The data cannot support signature scoring.', 'a-priori', 'no', 'None.'),
 # ---------------------------------------------------------------- added 26 Dec 2026
 ('scripts/state_annotation/population_assignment_audit.py', "SUPPORT_KIND = 'gene'",
  'Which resampling a profile preference must survive: the gene bootstrap, the leave-one-patient-'
  'out jackknife, or both. The published setting is the gene bootstrap.',
  'The gene bootstrap was built first and the patient jackknife added afterwards, so the published '
  'setting is the older one. They agree at 0.95 for 15 of the 16 states where a preference exists, '
  'and population_assignment_sensitivity runs the whole audit under all three settings: no state changes population under any '
  'of them.', 'post-hoc', 'no - the three settings give the same mapping',
  'The patient jackknife is the stronger test for an 11-dataset atlas and would be the better '
  'default; it changes nothing here, so the published setting was left as it was. UNRESOLVED.'),
 ('scripts/state_annotation/population_assignment_audit.py', 'MARKER_MARGIN_MIN = 0.0',
  'No minimum effect size is required of a challenger population: a marker-score margin and a '
  'profile-r margin of any size suffice, provided the resampling support clears SUPPORT_MIN.',
  'Support measures consistency, not magnitude, so a tiny but consistent difference can move a '
  'state - Myeloid_7 moved on a profile difference of 0.01. Setting a minimum would be the obvious '
  'guard, but any value for it would be arbitrary, so instead population_assignment_sensitivity reports what the assignment '
  'does at margins of 0, 0.25 and 0.50 (markers) and 0, 0.01 and 0.05 (profile).',
  'a-priori', 'yes - it permits the Myeloid_7 move',
  'Reporting stability over the range, which population_assignment_sensitivity now does, is more honest than picking one '
  'minimum. UNRESOLVED.'),
 ('scripts/state_annotation/population_assignment_sensitivity.py', 'GRID_BOOT = 400',
  'The sensitivity grid uses 400 gene bootstraps rather than the 1000 of the published run.',
  'Monte-Carlo resolution, not a scientific threshold: the support estimate carries a standard '
  'error near 0.02 at 400, well inside the 0.80-0.99 span the grid covers.', 'a-priori',
  'no - it sets the resolution of a sensitivity analysis', 'None; a larger grid would be slower '
  'and say the same.'),
 ('scripts/state_annotation/unresolved_state_evidence.py', "EXTRA = ['TNK_25']",
  'TNK_25 is examined cell by cell although the audit confirms it, because it is the only state '
  'whose assignment turns on a detection fraction (CD3E at 26.5%) rather than on a score.',
  'Chosen after seeing which assignment HARD_MIN decides; the decision inventory already records '
  'that HARD_MIN is post-hoc, and examining the state it decides is the response to that.',
  'post-hoc', 'no - it adds evidence and changes no assignment',
  'Every state whose verdict depends on a hard exclusion would be the general rule; TNK_25 is the '
  'only one in this atlas.'),
 ('scripts/state_annotation/unresolved_state_evidence.py', 'MIN_PAT_CELLS = 20',
  'A patient enters the per-patient marker test at 20 cells of the state.',
  'The same floor derive_cell_states uses for state recurrence, so the two are consistent.', 'a-priori',
  'no - it sets how many patients the per-patient test runs in', 'None; it is the project floor.'),
 ('scripts/state_annotation/metaprogramme_naming_verification.py', 'COVERS = ', 'The coverage bars the meta-programme naming is '
  'tested over: 10, 15, 20, 25, 30, 40 and 50 percent of the smaller gene list.',
  'COVER_MIN = 0.25 is the one number in the naming rule set by judgement, so the names are '
  'reported over a range around it rather than at one value. It is the only factor of the five '
  'tested that changes a name.', 'a-priori', 'no - it sets the span of a sensitivity analysis',
  'None; the span is wide enough to contain any defensible bar.'),
 ('scripts/state_annotation/malignant_name_evidence.py', 'C = {',
  'The written reading of the evidence for each of the sixteen malignant states - what supports '
  'the original name, what contradicts it, which literature is thyroid-specific and which is '
  'pan-cancer, and the name proposed - from which the curator set the final names.',
  'Every number in the review is read from a result file that already existed; the curation is '
  'the prose reading of those numbers and is marked as such, column by column. A claim about a '
  'transcriptional state is kept apart from a claim about a histological identity throughout, and '
  'all seven histotype words are recorded as not testable rather than disproved, because no '
  'histological annotation was scored anywhere in this work and all sixteen states come from '
  'papillary carcinoma.', 'post-hoc',
  'no - the review changed no number; it changed the names, which no number depends on',
  'A formal test against a histologically annotated reference would settle the histotype claims; '
  'no such reference is available here. UNRESOLVED.'),
 ('scripts/state_annotation/metaprogramme_name_evidence.py', 'C = {',
  'The same reading for the seven NMF meta-programmes, including the judgement that MP2 and MP4 '
  'are interpretable and that their gene-triple names were an artefact of the coverage bar.',
  'The bar is computed against the smaller gene list, so a 50-gene programme needs 4 of the '
  '16-gene TDS (MP2 has 2) or 13 of a 200-gene junction set (MP4 has 4); the library holds no '
  'adhesion set under 150 genes. Conversely the leading hit for MP1, MP2 and MP4 is matched on '
  'genes that are not that set\'s namesake biology, which is why no label is inherited from it.',
  'post-hoc', 'no - the computed names, the enrichment table and the 252-setting sensitivity '
  'analysis are unchanged and still reported in full',
  'Adding a small published adhesion set and a larger thyroid set to the reference library would '
  'let the automatic rule reach MP2 and MP4, but it would also change what the sensitivity '
  'analysis means. UNRESOLVED.'),
]

COLS = ['code_location', 'decision_token', 'decision', 'rationale_and_evidence',
        'provenance_in_time', 'materially_affects_conclusions', 'more_objective_alternative']


def main():
    T = pd.DataFrame(D, columns=COLS)
    miss = []
    for _, r in T.iterrows():
        p = f'{ROOT}/{r.code_location}'
        if not os.path.exists(p):
            miss.append((r.code_location, 'file missing'))
        elif r.decision_token not in open(p, errors='ignore').read():
            miss.append((r.code_location, f'token {r.decision_token!r} not found'))
    if miss:
        for m in miss:
            print('STALE:', m)
        sys.exit('the inventory has drifted from the code')
    T.to_csv(f'{OUT}/table_decision_inventory.tsv', sep='\t', index=False)
    print(f'{len(T)} decisions, all located in the code')
    print(T.provenance_in_time.value_counts().to_string())
    print('\nmaterially affects the conclusions:')
    print(T[T.materially_affects_conclusions.str.startswith('yes')][
        ['code_location', 'decision_token']].to_string(index=False))
    print('\ndecisions left open:')
    for _, r in T[T.more_objective_alternative.str.contains('UNRESOLVED')].iterrows():
        print(f'  {r.code_location}  {r.decision_token}')


if __name__ == '__main__':
    main()
