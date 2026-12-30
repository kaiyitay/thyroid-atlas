"""Supplementary Tables 1-14 for the paper, built from the v3 result tables (no new analysis).

Output  results/v3_figures/supp_tables/Supplementary_Tables.xlsx
        - 'Contents' tab: number, title, legend, where cited, source file(s)
        - one tab per table (sub-tables as separate tabs, e.g. 'Table S4a'); each tab starts with the title
          and legend, then the table. Large tables go in Excel as the Nature-family guidelines recommend.
        results/v3_figures/supp_tables/tsv/  the same tables as plain TSV
Names   state_id = internal ID used in code and figures; state_name = atlas label (TME) or ID + top markers (malignant).
"""
import os, sys, json
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
R = f'{ROOT}/results'
OUT = f'{R}/v3_figures/supp_tables'
os.makedirs(f'{OUT}/tsv', exist_ok=True)
rd = lambda p, **k: pd.read_csv(f'{R}/{p}', sep='\t', **k)

# ---------------------------------------------------------------- names
ANN = rd('v3_states/annotation/state_annotation.tsv').set_index('state')
TIERS = rd('v3_states/annotation/state_tiers_curated.tsv').set_index('state')
MK = json.load(open(f'{R}/v3_states/state_markers_v3c.json'))
NAMES = json.load(open(f'{R}/v3_fna/inputs/state_names.json'))        # id -> 'Malignant_1 (ARMCX3/CLIC3/TG)'
CURATED = TIERS.index[TIERS.tier == 'robust'].tolist()
COMP_NAME = {'Malignant': 'Malignant thyrocyte', 'TNK': 'T/NK', 'B': 'B/plasma', 'Myeloid': 'Myeloid (incl. mast, pDC)',
             'Stroma': 'Fibroblast/mural', 'Endothelial': 'Endothelial', 'Malignant_ATC': 'Malignant (ATC)'}


def sname(sid):
    if sid in ANN.index: return ANN.label[sid]
    m = MK.get(sid, [])
    return f'{sid} {"/".join(m[:2])}' if m else sid


# The name the figures print: parent population plus one representative marker, with a finer subtype
# only where canonical markers support it. The pipeline label in state_name is left untouched.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from state_annotation.canonical_population_markers import display_name as _disp, state_id as _sid
_HIER = pd.read_csv(f'{R}/v5_states/table_population_hierarchy.tsv', sep='\t')
_S2P = dict(zip(_HIER.state, _HIER.population))


_MALANN = json.load(open(f'{R}/v5_states/state_annotation.json'))['states']


def dname(sid):
    """The name the figures print: Fig. 2's short name for a malignant state, population plus
    representative marker for a microenvironmental one."""
    if sid in _S2P:
        return _disp(sid, ANN.label.get(sid, ''), _S2P[sid])
    sh = _MALANN.get(sid, {}).get('short')
    if sh:
        return f'{_sid(sid)}  {sh}'
    m = MK.get(sid, [])
    return f'{_sid(sid)}  {"/".join(m[:2])}' if m else _sid(sid)


def sig_id(sig):
    """signature string in result tables -> (state_id or '', display name)"""
    sid = sig.split(' (')[0].split(' ')[0]
    if sid in TIERS.index: return sid, sname(sid)
    return '', sig


def add_names(df, col='signature'):
    ids = df[col].map(lambda s: sig_id(s)[0]); nm = df[col].map(lambda s: sig_id(s)[1])
    df = df.drop(columns=col)
    df.insert(0, 'signature_name', nm); df.insert(0, 'state_id', ids)
    return df


def kind_of(s, k=None):
    if k is not None and isinstance(k, str): return k
    return 'state' if sig_id(s)[0] else ('cell-restricted pathway' if '-restricted:' in s else 'bulk gene set')


TABLES = []      # (tab, number, title, legend, cited, sources, df)


def T(tab, num, title, legend, cited, sources, df):
    TABLES.append((tab, num, title, legend, cited, sources, df))


# ================================================================ Results 1 - atlas
TIS = {'primary': 'Primary tumour', 'paratumor': 'Paratumour', 'LN_met': 'LN metastasis', 'LN_met_recurrent': 'Recurrent LN metastasis',
       'distant_met': 'Distant metastasis', 'benign_nodule': 'Benign nodule', 'normal': 'Normal thyroid'}
slog = rd('dataset_census/table_search_log.tsv'); crit = rd('dataset_census/table_eligibility_criteria.tsv')
T('Table S1a', 'S1a', 'Dataset search and eligibility criteria',
  'Top: GEO DataSets queries (NCBI E-utilities), run date and number of series returned. Bottom: eligibility criteria '
  'applied to every candidate (A, single-cell atlas; F, FNA arm). Bulk tissue cohorts with nodal annotation were '
  'not identified by a systematic search; those considered are listed in Table S1b.',
  'Results 1; Methods (Data sources)', 'scripts/data_preparation/dataset_census.py; dataset_census/table_search_log.tsv; dataset_census/table_eligibility_criteria.tsv',
  [slog, crit])
scr = rd('dataset_census/table_dataset_screening.tsv')
T('Table S1b', 'S1b', 'Screening of every candidate dataset',
  'All series returned by the GEO queries (Table S1a) plus datasets from ArrayExpress, GDC and the literature. '
  'decision: Included; Included (external validation) (meets the atlas criteria but was identified after the atlas '
  'was built, so analysed as an independent cohort, Table S5b); Excluded after deduplication (its libraries '
    'were already in the atlas under another accession); Excluded (criterion = first criterion failed); '
  'Not analysed (bulk tissue cohort not used). note: content as stated '
  'in the GEO/ArrayExpress record or found on inspection of the downloaded files. geo_samples: number of GEO sample '
  'records, which can differ from the number of libraries or patients.',
  'Results 1; Methods (Data sources)', 'dataset_census/table_dataset_screening.tsv (built by scripts/data_preparation/dataset_census.py from dataset_census/geo_raw_hits.tsv)', scr)

ann = pd.read_csv(f'{ROOT}/data/raw/annotations/sample_annotation_v3.tsv', sep='\t')
SUBT = {'classical': 'Classical PTC', 'Classical PTC': 'Classical PTC', 'follicular_variant': 'Follicular-variant PTC',
        'tall_cell': 'Tall-cell PTC', 'Tall Cell Variant': 'Tall-cell PTC', 'diffuse_sclerosing': 'Diffuse sclerosing PTC',
        'Diffuse Sclerosing Variant': 'Diffuse sclerosing PTC', 'Anaplastic': 'ATC'}
COND = {'PTC': 'PTC', 'ATC': 'ATC', 'goiter': 'Goitre', 'adenoma_normal': 'Normal thyroid (follicular adenoma patient)',
        'normal_donor': 'Normal donor', 'thymic_ca_normal': 'Normal thyroid (thymic carcinoma patient)'}
SRC = {'Pu2021 SuppData1': 'Pu et al. 2021, Supplementary Data 1',
       'Wang2025 TableS1; GSM-to-patient order assumed from GEO sample order': 'Wang et al. 2025, Table S1 (sample-to-patient order inferred from GEO)'}
DRV = {'BRAF V600E': 'BRAF V600E', 'RET/FARP1 fusion': 'RET-FARP1 fusion'}
nt = ann.notes.fillna('')
ann2 = pd.DataFrame({
    'dataset': ann.dataset, 'sample': ann['sample'], 'patient': ann.patient, 'tissue': ann.tissue.map(TIS),
    'patient_diagnosis': ann.condition.map(COND), 'histology': ann.subtype.map(SUBT),
    'N_stage': ann.N_stage, 'T_stage': ann.T_stage, 'ETE': ann.ETE,
    'M_stage': np.where(nt.eq('M1'), 'M1', None), 'driver': nt.map(DRV),
    'treated_before_sampling': ann.treated.astype(str).eq('True'), 'pooled_library': ann.pooled.astype(str).eq('True'),
    'platform': ann.platform.replace({'10x': '10x Genomics', 'BD_WTA': 'BD Rhapsody (WTA)', 'BD_Rhapsody': 'BD Rhapsody'}),
    'submitter_label': nt.where(~nt.isin(list(SRC) + list(DRV) + ['M1', 'BD Rhapsody', 'treated', 'recurrent, treated', '']), None),
    'clinical_source': nt.map(SRC)})
ann2.loc[ann.subtype.eq('locally advanced'), 'submitter_label'] = ann2.submitter_label.fillna('') + ' (locally advanced PTC)'
q1 = rd('v3_qc/table_qc_step1_cell_filter.tsv').drop(columns=['dataset', 'patient', 'tissue'])
q1 = q1.rename(columns={'barcodes': 'barcodes_deposited', 'removed_umi_mad': 'removed_UMI_outlier', 'removed_genes_mad': 'removed_gene_outlier',
                        'removed_mt': 'removed_mitochondrial', 'removed_floor': 'removed_below_200_genes_or_500_UMI', 'kept': 'cells_after_cell_QC',
                        'pct_kept': 'pct_after_cell_QC', 'umi_window': 'UMI_window_5MAD', 'genes_window': 'gene_window_5MAD',
                        'mt_threshold': 'mitochondrial_pct_threshold'})
q2 = rd('v3_qc/table_qc_per_sample.tsv')[['sample', 'doublets', 'doublet_pct', 'singlets', 'median_contamination',
                                          'pct_cells_contam_gt_0_3', 'median_umi', 'median_genes']]
q2 = q2.rename(columns={'doublets': 'doublets_scDblFinder', 'singlets': 'final_cells', 'median_contamination': 'median_DecontX_contamination',
                        'pct_cells_contam_gt_0_3': 'pct_cells_contamination_above_0.3', 'median_umi': 'median_UMI_final', 'median_genes': 'median_genes_final'})
cf = rd('v3_fna/inputs/sample_compartment_fractions.tsv').add_prefix('fraction_').rename(columns={'fraction_sample': 'sample'})
s2 = ann2.merge(q1, on='sample', how='left').merge(q2, on='sample', how='left').merge(cf, on='sample', how='left')
T('Table S2', 'S2', 'Sample annotation, quality control and cell composition',
  'One row per scRNA-seq sample (116 samples, 81 patients). Clinical annotation as deposited by the submitters or '
  'given in the original publication (clinical_source); blank = not reported. QC columns give the cells removed by each filter (a cell can fail several), doublets, ambient-RNA '
  'contamination and final cells; fraction_* columns give the share of final cells in each compartment.',
  'Results 1; Fig. 1b,f; Supplementary Fig. 1', 'data/raw/annotations/sample_annotation_v3.tsv; v3_qc/table_qc_step1_cell_filter.tsv; '
  'v3_qc/table_qc_per_sample.tsv; v3_fna/inputs/sample_compartment_fractions.tsv', s2)

bm = rd('v3_atlas/table_integration_benchmark.tsv')
bm = bm[bm.Embedding != 'Metric Type'].replace({'X_pca': 'Unintegrated PCA', 'X_harmony_sample': 'Harmony (sample)',
                                                 'X_harmony_ds_sample': 'Harmony (dataset + sample)'})
T('Table S3a', 'S3a', 'Integration benchmark (scib-metrics)',
  'Bio-conservation and batch-correction metrics for three embeddings on a stratified subsample; labels are '
  'embedding-independent cell-level marker labels. Harmony on sample (highest total) was used for clustering.',
  'Results 1; Supplementary Fig. 2a', 'v3_atlas/table_integration_benchmark.tsv', bm)
sep = rd('v3_states/check1_tumour_vs_paratumour_separation.tsv')
T('Table S3b', 'S3b', 'Tumour vs paratumour thyrocyte separation before and after integration',
  'Per patient with both malignant and paratumour thyrocytes: cross-validated AUROC (logistic regression, first 30 '
  'dimensions) and kNN purity (20 neighbours) in the uncorrected PCA and the Harmony embedding.',
  'Results 1; Supplementary Fig. 2b,c', 'v3_states/check1_tumour_vs_paratumour_separation.tsv', sep)
ca = rd('v3_atlas/table_cluster_annotation.tsv')
T('Table S3c', 'S3c', 'Compartment assignment of global clusters',
  'Leiden (resolution 2.0) clusters of the integrated atlas: assigned compartment, cells, agreement with cell-level '
  'marker labels, runner-up compartment and score margin, G2/M fraction, low-confidence flag and the CellTypist '
  '(Immune_All_Low, majority voting) top label for immune clusters.',
  'Results 1; Methods', 'v3_atlas/table_cluster_annotation.tsv', ca)

# ================================================================ Results 2 - malignant
cnv = rd('v3_malignant/table_cnv_per_patient.tsv')
T('Table S4a', 'S4a', 'Inferred CNV per patient',
  'infercnvpy run per patient against the patient\'s own non-epithelial reference: thyrocytes and reference cells, '
  'share of CNV-positive cells in tumour, paratumour and reference cells, and (ATC) mesenchymal cells queried and '
  'called by clone matching. Patients with too few cells were skipped (note).',
  'Results 2; Supplementary Fig. 3', 'v3_malignant/table_cnv_per_patient.tsv', cnv)
cb = rd('v3_malignant/table_call_basis_by_tissue.tsv')
T('Table S4b', 'S4b', 'Evidence behind malignant calls, by dataset and tissue',
  'Number of thyrocytes called malignant by CNV + expression, CNV only, expression only or metastatic site only, '
  'and not malignant. "CNV (ATC, dedifferentiated)": cells from anaplastic regions annotated as mesenchymal whose CNV '
  'profile matched the patient\'s epithelial tumour clone; they were moved to the thyrocyte compartment. '
  'Paratumour/normal thyrocytes are never called malignant.',
  'Results 2; Supplementary Fig. 3a', 'v3_malignant/table_call_basis_by_tissue.tsv', cb)
fp = rd('v3_malignant/table_false_positive_rate_paratumour.tsv')
pc = rd('v3_malignant/table_paratumour_contamination.tsv')
T('Table S4c', 'S4c', 'False-positive rate in paratumour thyrocytes and contaminated paratumour samples',
  'Top: per dataset, share of paratumour/normal thyrocytes that are CNV-positive or expression-high (false-positive '
  'rate). Bottom: per paratumour sample, CNV-positive share vs the reference rate; tumour_contaminated = TRUE '
  'samples were excluded from thresholds and tumour-normal comparisons.',
  'Results 2; Supplementary Fig. 3c', 'v3_malignant/table_false_positive_rate_paratumour.tsv; v3_malignant/table_paratumour_contamination.tsv',
  [fp, pc])
mv_ = rd('v3_malignant/validation/table_malignant_validation.tsv').rename(columns={'Unnamed: 0': 'state'})
T('Table S4d', 'S4d', 'Robustness of the 16 malignant states to how malignant cells were called',
  'Per state: cells; share CNV-confirmed (all tissues, primary); patients with >= 20 CNV-confirmed cells. CNV_only: the '
  '1,496 CNV-confirmed untreated malignant cells re-clustered on their own; best AUROC of the state signature for any '
  'cluster of >= 20 cells (recovered if >= 0.8). AUROC_state_vs_nonmalignant_thyrocytes: state cells vs up to 30,000 '
  'non-malignant thyrocytes (normal and uncontaminated paratumour). recovered_in_nonmalignant: same recovery rule applied '
  'within non-malignant thyrocytes (>= 0.8 = the programme also forms a cluster in non-malignant cells). Calling genes '
  'removed: the 31 genes of the PTC and differentiation scores used to call malignancy were dropped from each signature; '
  'TCGA N1 and ETE odds ratios (base model, Table S9a) with the original and reduced signatures, and the correlation of the two scores.',
  'Results 2; Methods (Malignant calling)', 'v3_malignant/validation/ (scripts/atlas_construction/malignant_call_sensitivity.py)', mv_)

# ---- state catalogue (103 curated)
st = pd.concat([rd(f'v3_states/table_states_{c}.tsv').assign(comp=c) for c in ['Malignant', 'TNK', 'B', 'Myeloid', 'Stroma', 'Endothelial']])
st['state'] = st.state.replace({'B_15': 'Myeloid_29'}); st.loc[st.state == 'Myeloid_29', 'comp'] = 'Myeloid'
st = st.set_index('state')
tc = rd('v3_states/check2_state_tissue_composition.tsv'); tc['state'] = tc.state.replace({'B_15': 'Myeloid_29'})
tc = tc.set_index('state')[[c for c in tc.columns if c.startswith('share_')]]
rows = []
for s in CURATED:
    r = st.loc[s]
    rows.append(dict(state_id=s, state_name=sname(s), display_name=dname(s),
                     compartment=COMP_NAME[TIERS.comp[s]],
                     family=ANN.family.get(s, 'Malignant state'), description=ANN.description.get(s, ''),
                     flag=ANN.flag.get(s, '') if isinstance(ANN.flag.get(s, ''), str) else '',
                     n_cells=int(TIERS.n_cells[s]), n_patients_ge20_cells=int(r.n_patients_ge20), n_datasets_ge20_cells=int(r.n_datasets_ge20),
                     top_dataset=r.top_dataset, top_dataset_share=r.top_dataset_share, top_patient_share=r.top_patient_share,
                     datasets_tested=r.datasets_tested, datasets_replicated=r.datasets_replicated, heldout_AUROC=r.heldout_AUROC,
                     median_genes=r.median_genes, median_umi=r.median_umi, curation=TIERS.curation.get(s, '') if isinstance(TIERS.curation.get(s, ''), str) else '',
                     **tc.loc[s].to_dict(), top25_markers=', '.join(MK.get(s, []))))
cat = pd.DataFrame(rows)
ext = rd('v3_external/table_external_state_replication.tsv').set_index('state')
cat['external_pooled_AUROC'] = cat.state_id.map(ext.pooled_best_AUROC)
cat['external_replicated'] = cat.state_id.map(ext.pooled_replicated)
cat['external_sources_tested'] = cat.state_id.map(ext.sources_tested)
cat['external_sources_replicated'] = cat.state_id.map(ext.sources_replicated)
cols = [c for c in cat.columns if c != 'top25_markers'] + ['top25_markers']; cat = cat[cols]
cat['_o'] = cat.compartment.map({v: i for i, v in enumerate(COMP_NAME.values())})
cat = cat.sort_values(['_o', 'family', 'state_id']).drop(columns='_o')
T('Table S5a', 'S5a', 'Catalogue of the 103 curated cell states',
  'One row per robust state (16 malignant, 87 TME). state_id and state_name are the identifier and label used '
  'throughout the code and unchanged from the pipeline; display_name is the name the figures print, formed from the '
  'state\'s parent population and one representative marker, with a finer subtype only where several canonical '
  'markers support it (Methods). family: level-2 grouping used in Fig. 3. Recurrence = patients and datasets contributing '
  '>= 20 cells; replication = leave-one-dataset-out AUROC of the held-out cluster best matched by the signature '
  '(replicated if >= 0.8). share_*: fraction of the state\'s cells from each tissue type. top25_markers: Wilcoxon '
  'markers vs the rest of the compartment (padj < 0.01, logFC > 0.5, detected in >= 20% of cells; stress genes '
  'excluded), used as the state signature. Flag "long-transcript-rich": retained, see Methods. external_*: '
  'replication in the independent external single-cell cohort (6 datasets not used to define the states; same AUROC >= 0.8 '
  'rule, pooled and per source; Supplementary Table 5b).',
  'Results 2-3; Fig. 2b-d; Fig. 3; Supplementary Figs. 5-7',
  'v3_states/table_states_*.tsv; v3_states/annotation/state_annotation.tsv; v3_states/annotation/state_tiers_curated.tsv; '
  'v3_states/state_markers_v3c.json; v3_states/check2_state_tissue_composition.tsv', cat)

exa = rd('v3_external/external_sample_annotation.tsv').drop(columns='reader').rename(columns={'condition': 'patient_diagnosis'})
exa['tissue'] = exa.tissue.map(TIS)
exq = rd('v3_external/table_external_qc.tsv')
exa = exa.merge(exq, on=['dataset', 'sample'], how='left')
exl = rd('v3_external/table_external_state_replication_long.tsv')
exl.insert(1, 'state_name', exl.state.map(sname))
exc = rd('v3_external/table_external_compartments.tsv').rename(columns={'Unnamed: 0': 'dataset'})
T('Table S5b', 'S5b', 'External single-cell validation cohort',
  'Six datasets eligible under the Table S1a criteria but not used to build the atlas, analysed as an independent '
  'validation cohort. Top: samples, clinical annotation as deposited, and cell QC (same rules as Table S2). Middle: '
  'final cells per compartment (cluster-level marker assignment). Bottom: for each atlas state, compartment and source '
  '(one source = one study; GSE264080 and GSE263784 pooled; sources with >= 200 compartment cells; "all external" = '
  'pooled), the best AUROC of any external cluster (>= 20 cells) for the state signature; replicated = AUROC >= 0.8. '
  'Pools above 30,000 cells were randomly subsampled to 30,000. Last: null control, 100 random 25-gene sets per '
  'compartment (genes detected in >= 5% of cells) scored with the same rule on the pooled cells.',
  'Results 2-3; Methods (External validation)', 'v3_external/*.tsv (scripts/external_validation/external_cohort_qc.py, external_state_recovery.py, external_recovery_null.py)',
  [exa, exc, exl, rd('v3_external/table_external_null.tsv')])

spc = rd('v3_external/specificity/table_external_specificity.tsv')
spc = spc.drop(columns=['matched_null_median', 'matched_null_p', 'matched_null_FDR'])   # 50-set null superseded by 1,000 sets
T('Table S5d', 'S5d', 'Specificity of external state recovery',
  'Pooled external cohort, per compartment (subsampled as Table S5b). For each atlas state: number of external clusters, '
  'best and second-best cluster AUROC and their margin; whether the best cluster is also the best cluster of another '
  'recovered state; one-to-one assignment of states to clusters (Hungarian algorithm on the AUROC matrix) and whether '
  'the state is still recovered (AUROC >= 0.8) under it. Matched null: 1,000 random gene sets matched gene-by-gene '
  'to the signature on mean expression and detection (20 x 5 bins), scored identically to the signature with a '
  'vectorised score (set mean minus same-bin control mean; best_AUROC_fast); median and 95th percentile of the null '
  'best AUROC, empirical P and BH FDR. recovered_specific = recovered, one-to-one recovered and null FDR < 0.05.',
  'Results 2-3; Fig. 3f; Methods (External validation)', 'v3_external/specificity/ (scripts/external_validation/external_recovery_specificity.py, external_recovery_matched_null.py)', spc)

mp = rd('v3_states/table_malignant_metaprogrammes.tsv').rename(columns={'Unnamed: 0': 'meta_programme'})
mpg = json.load(open(f'{R}/v3_states/malignant_metaprogrammes.json'))
mp['recurrent_ge3_patients_ge2_datasets'] = (mp.n_patients >= 3) & (mp.n_datasets >= 2)
mp['genes_50'] = mp.meta_programme.map(lambda k: ', '.join(mpg.get(k, [])))
mp = mp.drop(columns=['top_genes'], errors='ignore')

pbm = rd('v3_states/pseudobulk_markers/table_pseudobulk_markers.tsv').rename(columns={'Unnamed: 0': 'state'})
T('Table S5c', 'S5c', 'Patient-level (pseudobulk) marker signatures compared with the canonical markers',
  'Per state: patients with >= 20 cells in the state and in the rest of its clustering compartment; top 25 markers '
  'from patient-level pseudobulk contrasts (moderated t of per-patient log2 ratios; mean difference > 0.5); overlap '
  'with the canonical 25 markers; number of canonical markers with patient-level support (moderated t > 2); Pearson '
  'r of the two signature scores in TCGA; TCGA N1 and ETE odds ratios (base model as Table S9a) and BH FDR with the '
  'canonical and the pseudobulk signatures. The canonical signatures are used throughout the paper.',
  'Results 8; Methods (Signatures)', 'v3_states/pseudobulk_markers/ (scripts/state_annotation/pseudobulk_state_markers.py)', pbm)

T('Table S6', 'S6', 'Malignant NMF meta-programmes',
  'Integration-free programmes from per-sample NMF (k = 4-9; top 50 genes), clustered into meta-programmes '
  '(Gavish et al. 2023). Number of contributing programmes, samples, patients and datasets; the seven recurrent '
  'meta-programmes (>= 3 patients, >= 2 datasets) are shown in Fig. 2e.',
  'Results 2; Fig. 2e', 'v3_states/table_malignant_metaprogrammes.tsv; v3_states/malignant_metaprogrammes.json', mp)

# ================================================================ Results 3 - audit/curation
au = rd('v3_states/annotation/state_audit.tsv')
cu = rd('v3_states/annotation/state_curation.tsv').set_index('state')
au['final_tier'] = au.state.map(TIERS.tier)
au['curation_action'] = au.state.map(cu.action).fillna('')
au['curation_new_state'] = au.state.map(cu.new_state).fillna('')
au['curation_reason'] = au.state.map(cu.reason).fillna('')
au['state_name'] = au.state.map(lambda s: sname(cu.new_state[s]) if s in cu.index and isinstance(cu.new_state[s], str) else sname(s))
au = au.rename(columns={'tier': 'tier_before_curation', 'n': 'n_cells'})
au = au[['state', 'state_name', 'comp'] + [c for c in au.columns if c not in ('state', 'state_name', 'comp')]]
T('Table S7a', 'S7a', 'Quality audit and curation of all 125 candidate states',
  'Audit metrics relative to the compartment median (genes_relative, ribosomal_relative, doublet_score_relative), largest dataset/patient share, '
  'number of non-housekeeping genes among the top-10 markers, foreign-lineage marker expression (fraction of cells '
  'and fold over peer states), long-transcript and immediate-early z-scores, flags raised, tier before curation, '
  'curation action and reason, and final tier. Thresholds are given in Methods.',
  'Results 3; Supplementary Fig. 4f-h', 'v3_states/annotation/state_audit.tsv; v3_states/annotation/state_curation.tsv; '
  'v3_states/annotation/state_tiers_curated.tsv', au)
ml = pd.concat([rd(f'v3_states/table_merge_log_{c}.tsv').assign(compartment=c)
                for c in ['Malignant', 'Malignant_ATC', 'TNK', 'B', 'Myeloid', 'Stroma', 'Endothelial']])
ml = ml[['compartment'] + [c for c in ml.columns if c != 'compartment']]
T('Table S7b', 'S7b', 'Cluster-merging log',
  'Every pairwise test between over-clusters (Leiden 2.0) within each compartment: test used (paired pseudobulk or '
  'unpaired), patients compared, number of separating genes (paired log2FC > 1, sign consistent in >= 80% of '
  'patients, FDR < 0.05) and whether the pair was merged (< 10 separating genes).',
  'Methods (Cell-state discovery); Supplementary Fig. 4', 'v3_states/table_merge_log_*.tsv', ml)

# Table S7c carries the malignant-state naming evidence. It is cited in the Results, the Methods and
# the Fig. 2 legend, so it is built here rather than left as a dangling cross-reference. Long form:
# one row per state x reference programme, with the prose evidence sentence repeated on each row of a
# state so the tab can be filtered either way.
_MA = json.load(open(f'{R}/v5_states/state_annotation.json'))['states']
sp = rd('v5_states/table_state_programme_scores.tsv')
sp['state_identifier'] = sp.state.map(lambda x: _MA.get(x, {}).get('name', ''))
sp['biological_name'] = sp.state.map(lambda x: _MA.get(x, {}).get('bio_name', ''))
sp['evidence_class'] = sp.state.map(lambda x: _MA.get(x, {}).get('evidence_class', ''))
sp['naming_evidence'] = sp.state.map(lambda x: _MA.get(x, {}).get('basis', ''))
sp['_o'] = sp.state.str.split('_').str[1].astype(int)
sp = sp[['state', 'state_identifier', 'biological_name', 'evidence_class', 'programme',
         'n_patients', 'genes_found', 'mean_centred', 't', 'p', 'FDR', 'naming_evidence', '_o']]
sp = sp.sort_values(['_o', 'programme']).drop(columns='_o')
assert sp.biological_name.ne('').all(), 'a malignant state lost its biological name'
T('Table S7c', 'S7c', 'Malignant-state names and the evidence behind them',
  'One row per malignant state and reference programme. mean_centred is the programme score on patient-level '
  'pseudobulk, z-scored across patient x state profiles and then centred within patient; t, p and FDR are from a '
  'one-sample t test across patients (Benjamini-Hochberg within programme). genes_found is how many of the set\'s '
  'genes are measured in the atlas. Every programme scored here is a published gene set used exactly as its source '
  'defines it - the thyroid differentiation score, Reactome thyroxine biosynthesis, the Puram et al. partial-EMT '
  'meta-signature and MSigDB hallmarks; no hand-assembled marker panel is scored, and Table S11d records what was '
  'withdrawn and why. biological_name is the name the figures and the text print; state and state_identifier are '
  'the permanent identifiers, which the names do not change. evidence_class records what carries each name: '
  '"score" a reference-programme score, "score+concordance" a score and a published-programme match agreeing, '
  '"marker" the signature genes and, where stated, concordance, with NO scored gene set for that biology - the '
  'six marker-based names are M6, M7, M12, M13, M17 and M18 and no reader should take them for a tested result. '
  'naming_evidence is the full justification and repeats on every row of that state: it integrates marker-gene '
  'biology, these programme scores and published-programme concordance, and states where they disagree. A name '
  'was never inherited automatically from the top-ranked enrichment result; Table S7d gives the full review the '
  'names were set from, including the candidate names that were considered and rejected. Where a match to a '
  'pan-cancer meta-programme of Gavish et al. is reported, that is concordance with a published programme '
  'definition and not independent validation of the identity the name implies.',
  'Results 2; Fig. 2b,e; Methods (Naming the malignant states)',
  'v5_states/table_state_programme_scores.tsv; v5_states/state_annotation.json', sp)

# ---- signature gene lists
SS = json.load(open(f'{R}/v3_fna/inputs/state_signatures.json'))
TR = json.load(open(f'{R}/v3_fna/inputs/tracked_signatures.json'))
GS = json.load(open(f'{ROOT}/data/processed/gene_sets_used.json'))
SC = json.load(open(f'{R}/v3_fna/inputs/state_compartment.json'))
sg = [dict(signature_type='state', signature_id=s, signature_name=sname(s), compartment=SC.get(s, ''), n_genes=len(g), genes=', '.join(g))
      for s, g in SS.items()]
sg += [dict(signature_type='cell-restricted pathway', signature_id='', signature_name=k, compartment=k.split('-restricted:')[0],
            n_genes=len(g), genes=', '.join(g)) for k, g in TR.items() if '-restricted:' in k]
sg += [dict(signature_type='bulk gene set (MSigDB Hallmark)' if k.startswith('HM ') else 'bulk gene set (curated)', signature_id='',
            signature_name=k, compartment='', n_genes=len(g), genes=', '.join(g)) for k, g in GS.items()]
sg = pd.DataFrame(sg)
T('Table S8', 'S8', 'Gene lists of all signatures',
  '103 state signatures (top-25 markers), 16 cell-restricted pathways (genes of a reference set whose mean expression '
  'in one compartment is >= 1.5x every other compartment and > 0.05) and the 67 bulk gene sets (50 MSigDB Hallmark, '
  '17 curated sets). Bulk scores are the mean of within-cohort z-scored genes. Eight of the 67 are listed here but '
  'no longer scored anywhere in the manuscript; Table S11d gives the reason for each.',
  'Results 2-8; Methods (Signatures)', 'v3_fna/inputs/state_signatures.json; v3_fna/inputs/tracked_signatures.json; '
  'data/processed/gene_sets_used.json', sg)

# ================================================================ Results 4 - invasion
tl = add_names(rd('v3_invasion/table_tcga_long.tsv').drop(columns=['cohort']))
S = rd('v3_invasion/table_invasion_association.tsv').rename(columns={'Unnamed: 0': 'signature'})
ss = S[['signature', 'OR_N1_stage_site', 'FDR_N1_stage_site']]
tl = tl.merge(add_names(ss).drop(columns='state_id'), on='signature_name', how='left')
tl.loc[tl.endpoint != 'N1', ['OR_N1_stage_site', 'FDR_N1_stage_site']] = np.nan
# The stage/site model drops no further patients (pT, ETE and source site are complete in the N1
# set), so its n and events equal the N1 row's; carried explicitly so every model states its own.
tl['n_stage_site'] = np.where(tl.endpoint == 'N1', tl.n, np.nan)
tl['n_pos_stage_site'] = np.where(tl.endpoint == 'N1', tl.n_pos, np.nan)
T('Table S9a', 'S9a', 'Association of atlas signatures with invasion in TCGA-THCA',
  'Logistic regression of each endpoint on the signature score per SD, over the 119 signatures (103 cell states and '
  '16 cell-restricted pathways). Endpoints and their sizes: N1 vs N0, n = 414 with 207 node-positive; any ETE, '
  'n = 463 with 143 events; gross ETE (pT4), n = 463 with 22 events. Models: unadj, score only; adj, + ABSOLUTE '
  'purity, age, sex, BRAF V600E and non-classical histology (6 parameters); comp, adj + the amount of the '
  'signature\'s own host compartment, scored from that lineage\'s markers (7 parameters), so an association that '
  'survives is not explained by how much of that cell type the tumour holds; N1_stage_site, the N1 adj model further '
  'adjusted for pT3-4, ETE and tissue-source site (16 parameters, n = 414 with 207 events), which mimics the N0/N1 '
  'matching of GSE60542. Each column is its own Benjamini-Hochberg family of 119 tests, one per signature: FDR was '
  'computed within endpoint and model, never pooled across them. At 22 events the gross-ETE models carry about 3 '
  'events per parameter, well below the usual 10, so those columns are read as descriptive. OR with 95% CI, P and '
  'FDR per model; AUROC of the unadjusted score.',
  'Results 4; Fig. 4a; Supplementary Fig. 10', 'v3_invasion/table_tcga_long.tsv; v3_invasion/table_invasion_association.tsv', tl)

g6 = add_names(rd('v3_invasion/table_gse60542_long.tsv').drop(columns=['cohort']))
lnp = S[['signature'] + [c for c in S.columns if c.startswith('LNpair_')]]
lnp = add_names(lnp).rename(columns=lambda c: c.replace('LNpair_', ''))
T('Table S10a', 'S10a', 'GSE60542 primary tumours: signature AUROC for N1, ETE and vascular invasion',
  'Mann-Whitney AUROC (and P) of each signature score for each endpoint in 28 primary PTCs (N0/N1 matched for stage '
  'by design).', 'Results 4; Methods (Replication)', 'v3_invasion/table_gse60542_long.tsv', g6)
T('Table S10b', 'S10b', 'GSE60542 LN metastases vs paired primaries',
  'For 17 LN metastasis-primary pairs: mean difference (LN minus primary, in SD of the score), pairs higher in the '
  'LN and Wilcoxon signed-rank P, before and after regressing out epithelial content (_epiadj).',
  'Results 4; Methods (Replication)', 'v3_invasion/table_invasion_association.tsv (LNpair_* columns)', lnp)

rp = rd('v3_invasion/replication/table_replication_per_signature.tsv').rename(columns={'kind': 'signature_type'})
rc = rd('v3_invasion/replication/table_replication_concordance.tsv')
T('Table S10c', 'S10c', 'Replication of TCGA N1 associations in GSE153659 and GSE60542',
  'Top: per signature, TCGA adjusted OR and FDR for N1 (Table S9a), and Mann-Whitney AUROC for N1 in GSE153659 '
  '(24 papillary microcarcinomas, 7 N1 vs 17 N0; scores as in TCGA) and in GSE60542 primaries (17 N1 vs 11 N0). '
  'same_direction: AUROC on the same side of 0.5 as the TCGA OR (TCGA-significant signatures only). Bottom: '
  'cohort-level test for groups of TCGA-significant signatures: mean signed AUROC shift (AUROC - 0.5, sign-flipped for '
  'signatures lower in N1 in TCGA; positive = replication), fraction pointing the same way, and P from 10,000 '
  'permutations of the N1 labels (one-sided for replication; two-sided for any consistent shift).',
  'Results 4; Methods (Replication)', 'v3_invasion/replication/table_replication_per_signature.tsv; '
  'v3_invasion/replication/table_replication_concordance.tsv (scripts/external_validation/bulk_cohort_replication.py)', [rp, rc])
cw = rd('v3_invasion/confounding/table_sensitivity_wide.tsv').rename(columns={'Unnamed: 0': 'signature'})
cw = cw[['signature', 'kind', 'compartment', 'class', 'r_with_TDS'] + [c for c in cw.columns if c.startswith(('OR|', 'FDR|', 'HR|'))]]
cw.columns = [c.replace('|', '_') for c in cw.columns]
cs = rd('v3_invasion/confounding/table_subgroup_concordance.tsv')
cb2 = rd('v3_invasion/confounding/table_braf_interaction.tsv')
cdc = rd('v3_invasion/confounding/table_driver_class_N1.tsv').rename(columns={'row_0': 'driver_class'})
cco = rd('v3_invasion/confounding/table_composite_by_braf_N.tsv')
T('Table S10d', 'S10d', 'Why the TCGA N1 associations do not replicate: sensitivity and subgroup analyses',
  'Top: per signature, TCGA odds ratio per SD and BH FDR for N1 under each model. base, as Table S9a; cleanN0, N0 '
  'restricted to patients with lymph nodes examined (62 N0 without examined nodes removed); +TDS, adding the TCGA thyroid '
  'differentiation score; +size/ETE, adding pT size class and any ETE; noETE_size, patients without ETE with pT size class '
  '(pT then reflects size only); classical, classical PTC only; BRAF / nonBRAF, BRAF V600E-mutant / wild-type only; full, '
  'cleanN0 + TDS + size + ETE. ETE base/+TDS, any ETE as the outcome. HR_DFS, Cox hazard ratio for disease-free '
  'survival (base covariates, then + TDS). r_with_TDS, Spearman correlation of the score with TDS. class: '
  'dedifferentiation axis = N1 association lost after adjusting for TDS; BRAF wild-type tumours only = significant in '
  'BRAF wild-type but not BRAF V600E tumours. Second: cohort-level concordance (as Table S10c) of the 60 TCGA-significant '
  'states and cell-restricted pathways within subgroups; the TCGA rows are in-sample and show where the signal lies. '
  'Third: per state, N1 odds ratio in BRAF wild-type and BRAF V600E tumours from a model with a score x BRAF interaction. '
  'Fourth: N1 rate by driver class (BRAF V600E; kinase fusion = RET, NTRK, BRAF, RAF1, ALK, LTK, FGFR2 or MET fusion; RAS '
  'mutation; RAS-like fusion = PAX8-PPARG or THADA; other/unknown), with fusions from TCGA PanCancer Atlas structural variants. '
  'Fifth: mean composite score of the 39 states higher in N1 (mean of z-scored state scores) and mean TDS, by BRAF status and '
  'N stage, with Mann-Whitney P for N1 vs N0 within each BRAF group.',
  'Results 4; Methods (Why associations do not replicate)',
  'v3_invasion/confounding/table_sensitivity_wide.tsv; table_subgroup_concordance.tsv; table_braf_interaction.tsv '
  'table_driver_class_N1.tsv; table_composite_by_braf_N.tsv (scripts/bulk_association/invasion_confounding_models.py)', [cw, cs, cb2, cdc, cco])

BR = 'v3_invasion/brs'
brs_qc = pd.DataFrame([json.load(open(f'{R}/{BR}/summary.json'))]).T.reset_index().rename(columns={'index': 'quantity', 0: 'value'})
T('Table S10e', 'S10e', 'BRAF-like vs RAS-like transcriptional subtype (reconstructed BRS) and the N1 associations',
  'The 71-gene BRAFV600E-RAS score (BRS; TCGA 2014) was reconstructed in TCGA-THCA: the 71 genes most different '
  'between BRAF V600E and RAS-hotspot tumours (Welch t), and rBRS = (r with RAS centroid - r with BRAF centroid)/2, '
  'from -1 (BRAF-like) to +1 (RAS-like). Top: summary (leave-one-out check of the score; rBRS N1 OR per SD in the '
  'base model, without BRAF V600E, and within BRAF wild-type tumours; states significant before and after adding rBRS). '
  'Middle: per state, Spearman r with rBRS; N1 OR in the base model and after adding rBRS (BH FDR); percent attenuation '
  'of the rBRS log OR when the state is added; FDR within BRAF wild-type tumours with and without rBRS. Bottom: '
  'attenuation of the rBRS association by compartment composites, the composite of states higher in N1 and TDS. '
  'Last: the 71 genes.',
  'Results 5; Methods (Molecular subtype)', f'{BR}/ (scripts/bulk_association/brs_reconstruction.py)',
  [brs_qc, rd(f'{BR}/table_states_rbrs.tsv').drop(columns=['OR_wildtype_plus_rBRS']), rd(f'{BR}/table_rbrs_attribution.tsv'), rd(f'{BR}/rbrs_genes.tsv')])

# ================================================================ Results 6 - FNA
rt = rd('v3_fna/retention/table_signature_retention.tsv')
keep = ['signature', 'tier', 'compartment', 'n_genes', 'n_measured', 'detected_frac_TCGA', 'detected_frac_GSE60542',
        'detected_frac_FNA', 'coh_TCGA', 'coh_GSE60542', 'coh_FNA', 'null_FNA', 'FDR_GSE60542', 'FDR_FNA', 'coh_tissue_n20_median',
        'coh_tissue_n20_p05', 'coh_tissue_n20_p95', 'excess_tissue', 'excess_FNA', 'coord_retention', 'coh_FNA adj', 'FDR_FNA adj',
        'r_tech_FNA', 'r_hb_FNA', 'blood_gene_frac', 'retained_of_coexpr', 'AUROC_sampled_vs_benign', 'AUROC_sampled_vs_missed',
        'abundance_tumour', 'detection', 'coordination', 'FNA_readout']
rt = add_names(rt[keep]).rename(columns={'tier': 'signature_type'})
T('Table S12a', 'S12a', 'Readout of atlas signatures in bulk FNA (E-MTAB-16876)',
  'Detection (share of genes at >= 25th within-sample percentile) and coordination (coherence = mean pairwise '
  'Spearman) in TCGA, GSE60542 and FNA; expression-matched null and BH FDR; coherence of 100 random 20-tumour '
  'subsets of GSE60542 (median, 5th and 95th percentile); coherence after removing the FNA technical axis (*_tech_axis_removed); '
  'correlation of the FNA score with the technical axis and the haemoglobin index (rho_*); share of '
  'tissue-coexpressed genes retained; AUROC of sampled-cancer vs benign and vs missed FNAs; and final readout class.',
  'Results 6; Fig. 7a,b; Supplementary Fig. 12', 'v3_fna/retention/table_signature_retention.tsv', rt)
gl = rd('v3_fna/retention/table_gene_level_retention.tsv')
gl = add_names(gl)
T('Table S12b', 'S12b', 'Gene-level retention in bulk FNA',
  'For each gene of each state / cell-restricted signature: leave-one-out correlation with the rest of the signature '
  'in GSE60542 and FNA vs the 95th percentile of 1,000 random genes; detected in FNA; retained = detected and '
  'co-expressed in FNA.', 'Results 6; Supplementary Fig. 9', 'v3_fna/retention/table_gene_level_retention.tsv', gl)
fg1 = rd('v3_fna/groups/table_group_composites.tsv'); fg2 = rd('v3_fna/groups/table_within_group_coherence.tsv')
fg3 = rd('v3_fna/groups/table_state_group_auroc.tsv')
T('Table S12c', 'S12c', 'Bulk FNA: lesion sampling and within-group co-expression',
  'E-MTAB-16876: 8 cancers where the needle sampled the nodule, 6 where it missed, 6 benign nodules. Top: composite '
  'scores (mean of z-scored state scores) for malignant states, the invasion-linked shortlist (Table S14) and each '
  'TME compartment; AUROC for sampled vs missed and sampled vs benign, bootstrap 95% CI (2,000 within-group resamples), '
  'exact two-sided permutation P (all relabellings) and BH FDR per comparison. Middle: per state, FNA gene-gene '
  'coherence before (raw) and after centring each gene within the three groups (within), each vs 200 '
  'expression-matched random gene sets (excess = coherence minus null median; BH FDR). Bottom: per-state AUROCs with exact P and FDR.',
  'Results 6; Methods (Bulk FNA)', 'v3_fna/groups/ (scripts/fna_analysis/fna_lesion_sampling.py)', [fg1, fg2, fg3])
scf = rd('v3_fna/scfna_capture/table_scfna_state_capture.tsv')
scf.insert(1, 'state_name', scf.state.map(sname)); scf = scf.drop(columns=['name'])
T('Table S13', 'S13', 'Capture of atlas immune states in single-cell FNA (GSE218743)',
  'For each immune state: best AUROC of any FNA cluster (>= 20 cells) for the state signature, size of that cluster, '
  'captured (AUROC >= 0.8; same rule as held-out replication) and share of lineage cells best matching the state, '
  'by condition (Hashimoto thyroiditis, checkpoint-inhibitor thyroiditis, control).',
  'Results 6; Supplementary Fig. 13', 'v3_fna/scfna_capture/table_scfna_state_capture.tsv', scf)

# ================================================================ readable columns, internal columns dropped
NAMEOF = lambda x: ', '.join(sname(i.strip()) for i in str(x).split(',')) if isinstance(x, str) else x
FIX = {
 'Table S3b': ([], {'AUROC | uncorrected PCA': 'AUROC_uncorrected_PCA', 'kNN purity | uncorrected PCA': 'kNN_purity_uncorrected_PCA',
                    'AUROC | Harmony (sample), used for clustering': 'AUROC_Harmony', 'kNN purity | Harmony (sample), used for clustering': 'kNN_purity_Harmony'}),
 'Table S3c': ([], {'leiden_2.0': 'cluster', 'agree_cell_level': 'agreement_with_cell_level_labels', 'second_best': 'runner_up_compartment',
                    'G2M_frac': 'fraction_G2M', 'margin': 'score_margin', 'flag': 'low_confidence_flag', 'celltypist_top': 'CellTypist_majority_label'}),
 'Table S4a': (['mes_pos_old_rule'], {'n_ref': 'reference_cells', 'cnv_pos_tumour': 'fraction_CNV_positive_tumour',
                    'cnv_pos_paratumour': 'fraction_CNV_positive_paratumour', 'cnv_pos_reference': 'fraction_CNV_positive_reference',
                    'n_mes_queried': 'ATC_mesenchymal_cells_tested', 'epi_clone_ok': 'epithelial_clone_ge20_CNV_positive_cells',
                    'corr_thr': 'clone_correlation_threshold', 'mes_pos_clone_matched': 'ATC_mesenchymal_cells_called_malignant'}),
 'Table S4c': ([], {'n': 'thyrocytes', 'cnv_pos': 'fraction_CNV_positive', 'ref_rate': 'reference_fraction_CNV_positive',
                    'CNV-positive': 'fraction_CNV_positive', 'expression-high': 'fraction_expression_high'}),
 'Table S5a': ([], {f'share_{k}': f'share_{v.replace(" ", "_")}' for k, v in TIS.items()}),
 'Table S7a': (['long_score', 'ieg_score'], {'state': 'state_id', 'comp': 'compartment', 'contam': 'median_DecontX_contamination',
                    'top_ds': 'top_dataset_share', 'top_pt': 'top_patient_share', 'n_pt20': 'patients_ge20_cells',
                    'genes_rel': 'genes_relative', 'ribo_rel': 'ribosomal_relative', 'dbl_rel': 'doublet_score_relative',
                    'long_z': 'long_transcript_z', 'ieg_z': 'immediate_early_z', 'flags': 'audit_flags'}),
 'Table S7b': ([], {'a': 'cluster_a', 'b': 'cluster_b', 'n_patients': 'patients_compared', 'n_de': 'separating_genes',
                    'centroid_r': 'centroid_correlation'}),
 'Table S9a': ([], {'kind': 'signature_type', **{f'{a}_{m}': f'{b}_{m}' for m in ('unadj', 'adj', 'comp') for a, b in (('lo', 'OR_lower95'), ('hi', 'OR_upper95'))}}),
 'Table S10a': ([], {}),
 'Table S12a': ([], {c: c.replace('coh_', 'coherence_').replace(' adj', '_tech_axis_removed') for c in
                     ['coh_TCGA', 'coh_GSE60542', 'coh_FNA', 'coh_tissue_n20_median', 'coh_tissue_n20_p05', 'coh_tissue_n20_p95', 'coh_FNA adj']}
                    | {'FDR_FNA adj': 'FDR_FNA_tech_axis_removed', 'null_FNA': 'coherence_null_FNA', 'r_tech_FNA': 'rho_technical_axis_FNA',
                       'r_hb_FNA': 'rho_haemoglobin_index_FNA'}),
 'Table S12b': (['cls', 'tier', 'compartment'], {'FNA': 'LOO_r_FNA', 'GSE60542': 'LOO_r_GSE60542', 'loo_null95_GSE60542': 'LOO_null95_GSE60542',
                    'loo_null95_FNA': 'LOO_null95_FNA', 'coexpr_tissue': 'coexpressed_in_tissue', 'coexpr_FNA': 'coexpressed_in_FNA',
                    'dz_vs_array': 'FNA_vs_array_tissue_level_shift', 'dz_vs_seq': 'FNA_vs_RNAseq_tissue_level_shift'}),
 'Table S13': ([], {'state': 'state_id', 'share_HT': 'share_Hashimoto', 'share_IRAE': 'share_checkpoint_thyroiditis', 'share_Normal': 'share_control'}),
}
new = []
for tab, num, ti, le, ci, so, df in TABLES:
    drop, ren = FIX.get(tab, ([], {}))
    def f(x):
        x = x.drop(columns=[c for c in drop if c in x]).rename(columns=ren)
        if 'tissue' in x and x.tissue.isin(list(TIS)).any(): x['tissue'] = x.tissue.map(TIS).fillna(x.tissue)
        for c in ('states_up_names', 'states_down_names'):
            if c in x: x[c] = x[c].map(NAMEOF)
        return x
    df = [f(x) for x in df] if isinstance(df, list) else f(df)
    new.append((tab, num, ti, le, ci, so, df))
TABLES = new


# ================================================================ write
def tidy(df):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == 'f':
            df[c] = df[c].map(lambda x: x if pd.isna(x) else float(f'{x:.4g}'))
    return df


xl = f'{OUT}/Supplementary_Tables.xlsx'
with pd.ExcelWriter(xl, engine='openpyxl') as W:
    contents = pd.DataFrame([dict(Table=f'Supplementary Table {n}', Tab=t, Title=ti, Legend=le, Cited_in=ci, Source_files=so,
                                  Rows=sum(len(x) for x in (df if isinstance(df, list) else [df])))
                             for t, n, ti, le, ci, so, df in TABLES])
    pd.DataFrame([['Supplementary Tables 1-15'], ['Thyroid single-cell atlas, invasion and FNA readout. One tab per table; '
                   'each tab starts with its title and legend. state_id = internal ID used in figures and code.']]).to_excel(
        W, sheet_name='Contents', index=False, header=False)
    contents.to_excel(W, sheet_name='Contents', index=False, startrow=3)
    for tab, num, ti, le, ci, so, df in TABLES:
        head = pd.DataFrame([[f'Supplementary Table {num} | {ti}'], [le]])
        head.to_excel(W, sheet_name=tab, index=False, header=False)
        row = 3
        for i, x in enumerate(df if isinstance(df, list) else [df]):
            tidy(x).to_excel(W, sheet_name=tab, index=False, startrow=row)
            tidy(x).to_csv(f'{OUT}/tsv/{tab.replace(" ", "_")}{"_" + "abcdef"[i] if isinstance(df, list) else ""}.tsv', sep='\t', index=False)
            row += len(x) + 3
    # light formatting: bold titles, wrap legend, freeze header
    from openpyxl.styles import Font, Alignment
    for ws in W.book.worksheets:
        ws['A1'].font = Font(bold=True, size=12)
        ws['A2'].alignment = Alignment(wrap_text=True, vertical='top')
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=min(max(ws.max_column, 1), 12))
        ws.row_dimensions[2].height = 75
        for col in ws.iter_cols(min_row=4, max_row=4):
            for cell in col: cell.font = Font(bold=True)
        if ws.title != 'Contents': ws.freeze_panes = 'A5'
print(contents[['Tab', 'Title', 'Rows']].to_string(index=False))
print('wrote', xl)
