"""Assemble the CZ CELLxGENE Discover submission object from the v3 atlas.

Schema 7.1.0 (chanzuckerberg/single-cell-curation, schema/7.1.0/schema.md). Every ontology term is
taken from data/curation/cellxgene_ontology_map.tsv, which records the basis for each mapping, and
is checked against the pinned ontologies of cellxgene-ontology-guide before it is written.

  cell_type_ontology_term_id  from cell_state_l1, which separates malignant from non-malignant
                              thyrocytes. Compartment-level CL terms only: the 103 cellular states,
                              the 32 populations and the tiers travel as ordinary obs columns, so
                              nothing is asserted in CL beyond what the compartment markers carry.
  disease_ontology_term_id    tumour, lymph-node and distant-metastasis samples carry the histology
                              term; paratumour, normal and benign nodules carry PATO:0000461.
  assay_ontology_term_id      per dataset, from the GEO extract protocol of each series.
  is_primary_data             False throughout. These cells were deposited by the original
                              submitters; this is a re-analysis.
  sex, development_stage,     "unknown". The contributing GEO series do not report donor sex, age
  self_reported_ethnicity     or ethnicity for the samples used here.

Gene identifiers. The schema requires the Ensembl gene_id of its pinned reference (GENCODE v48 /
Ensembl 114); the atlas carries HGNC symbols. Symbols are matched to that reference, pseudoautosomal
symbols resolving to two identifiers take the X-linked copy, and symbols with no match are dropped.
The dropped genes are written to table_gene_id_mapping.tsv with the reason, so the loss is auditable.

Matrices. X keeps the log-normalised values. raw.X must hold de-duplicated molecule counts, and
the atlas does not carry them: merge_samples.py documents layers['counts'] as the DecontX-
decontaminated matrix and drops its counts_raw layer, leaving the submitter counts only in the
per-sample files. Depositing the decontaminated matrix as raw would misstate it, so raw.X is
reassembled from data/processed/v3/samples/<sample>/matrix.mtx.gz in atlas cell order, with the
gene mapping merge_samples.py applies (genes absent from a library are zero-filled). X therefore
is not a normalisation of raw.X: it retains the ambient correction the analysis used, which the
collection description must state. Genes are subset identically in both.

Usage: python scripts/deposition/build_cellxgene_submission.py [--root TREE] [--out DIR]
       [--dry-run]
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import anndata as ad

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.paths import ROOT

SCHEMA_VERSION = '7.1.0'
TITLE = ('A harmonised single-cell atlas of thyroid cancer: 610,716 cells, '
         '103 recurrent transcriptional states')

# The curation table travels with the repository; the atlas and the result tables may sit in a
# separate data tree, so --root selects where they are read from.
MAP = f'{ROOT}/data/curation/cellxgene_ontology_map.tsv'
ATLAS = 'data/processed/v3/scrna_atlas_v2.h5ad'
STATE_LABELS = 'data/processed/v3/state_labels_v3c.tsv.gz'
POP_MAP = 'results/v5_states/population_mapping_final.tsv'
TIERS = 'results/v3_states/annotation/state_tiers_curated.tsv'
SAMPLES = 'data/processed/v3/samples'
ANN_V3 = 'data/raw/annotations/sample_annotation_v3.tsv'

# obs columns that record internal thresholds or build bookkeeping and are not informative to a
# reader of the deposited object.
DROP_OBS = ['expr_thr', 'cnv_ref_p99', 'cnv_corr_thr', 'meta_verified', 'epi_clone_ok',
            'core_set', 'notes', 'gsm_file_prefix', 'compartment_flag', 'marker_label_cell',
            'leiden_0.5', 'leiden_1.0', 'leiden_2.0']

# obs names CELLxGENE derives from the matching _ontology_term_id and which a curator must not set
RESERVED_OBS = ['assay', 'cell_type', 'development_stage', 'disease', 'experimental_condition',
                'observation_joinid', 'perturbation_types', 'self_reported_ethnicity', 'sex',
                'tissue']

# the atlas subtype column carries the same histology under several spellings
SUBTYPE_CANON = {
    'Classical PTC': 'classical', 'classical': 'classical',
    'Diffuse Sclerosing Variant': 'diffuse_sclerosing', 'diffuse_sclerosing': 'diffuse_sclerosing',
    'Tall Cell Variant': 'tall_cell', 'tall_cell': 'tall_cell',
    'follicular_variant': 'follicular_variant',
    'Anaplastic': 'anaplastic',
    # GSE250521 records these as "Stage: Locally advanced papillary thyroid carcinoma" and states no
    # histological variant, so they are papillary carcinoma not otherwise specified. Calling them
    # classical would assert a variant the submitters did not report.
    'locally advanced': 'papillary_nos',
    'normal': 'none', 'nan': 'none',
}
DISEASE_BY_SUBTYPE = {
    'classical': 'MONDO:0005075',
    'papillary_nos': 'MONDO:0005075',   # the parent PTC term: correct whatever the variant
    'diffuse_sclerosing': 'MONDO:0003701',
    'tall_cell': 'MONDO:0004103',
    'follicular_variant': 'MONDO:0006214',
    'anaplastic': 'MONDO:0006468',
}
TUMOUR_TISSUES = {'primary', 'LN_met', 'LN_met_recurrent', 'distant_met'}
NORMAL = 'PATO:0000461'


def load_map():
    """The curated mapping table, as three dicts keyed by atlas value."""
    m = pd.read_csv(MAP, sep='\t')
    out = {}
    for field in ('cell_type', 'tissue', 'assay'):
        sub = m[m.field == field]
        out[field] = dict(zip(sub.atlas_value, sub.ontology_term_id))
    return out


def check_terms(terms):
    """Every CURIE must exist in the pinned ontologies and must not be deprecated."""
    try:
        from cellxgene_ontology_guide.ontology_parser import OntologyParser
    except ImportError:
        raise SystemExit('pip install cellxgene-ontology-guide to verify the ontology terms')
    p = OntologyParser()
    bad = []
    for t in sorted(set(terms)):
        if t in ('unknown', 'na'):
            continue
        if not p.is_valid_term_id(t):
            bad.append((t, 'not a valid term id'))
        elif p.is_term_deprecated(t):
            bad.append((t, 'deprecated'))
    if bad:
        raise SystemExit('ontology terms rejected: ' + '; '.join(f'{t} ({why})' for t, why in bad))
    return True


def gene_reference_path(explicit=None):
    """Locate the schema's pinned human gene reference.

    cellxgene-schema ships it, but installing that package into the analysis environment pulls an
    older anndata than requirements.txt pins, so it is kept out of this environment. Pass
    --gene-reference to point at the file in a separate environment, or let this find an installed
    copy.
    """
    if explicit:
        if not os.path.exists(explicit):
            raise SystemExit(f'--gene-reference not found: {explicit}')
        return explicit
    try:
        import cellxgene_schema
        return os.path.join(os.path.dirname(cellxgene_schema.__file__),
                            'gencode_files', 'genes_homo_sapiens.csv.gz')
    except ImportError:
        raise SystemExit(
            'the pinned gene reference was not found. Install cellxgene-schema in a separate '
            'environment and pass --gene-reference <env>/lib/python*/site-packages/'
            'cellxgene_schema/gencode_files/genes_homo_sapiens.csv.gz')


def gene_id_table(symbols, ref_path):
    """Map HGNC symbols to the schema's pinned Ensembl identifiers.

    Returns (mapping, table). A symbol resolving to two identifiers is a pseudoautosomal gene; the
    X-linked copy is taken, which is the one the aligners report. A symbol with no match is dropped.
    """
    ref = pd.read_csv(ref_path, header=None,
                      names=['ensembl', 'symbol', 'chromosome', 'length', 'biotype'])
    by_symbol = ref.groupby('symbol')['ensembl'].apply(list).to_dict()
    chrom = dict(zip(ref.ensembl, ref.chromosome.astype(str)))

    rows, mapping = [], {}
    for s in symbols:
        ids = by_symbol.get(s, [])
        if len(ids) == 1:
            mapping[s] = ids[0]
            rows.append((s, ids[0], 'unique symbol match', 'kept'))
        elif len(ids) > 1:
            x = [i for i in ids if chrom.get(i) == 'X']
            pick = x[0] if x else sorted(ids)[0]
            mapping[s] = pick
            rows.append((s, pick, f'pseudoautosomal; {len(ids)} ids {sorted(ids)}; '
                                  f'X-linked copy taken' if x else
                                  f'{len(ids)} ids {sorted(ids)}; lowest id taken', 'kept'))
        else:
            rows.append((s, '', 'symbol absent from the pinned GENCODE reference', 'dropped'))
    table = pd.DataFrame(rows, columns=['symbol', 'ensembl_id', 'basis', 'outcome'])
    return mapping, table


def copy_csr_subset(src, dst, name, keep_idx, n_cols, rows_per_chunk=40000):
    """Stream a CSR matrix from one h5ad group to another, keeping only `keep_idx` columns.

    The atlas matrices hold about 1.0e9 non-zeros each; materialising a subset copy of both in
    memory would need roughly twice the machine's RAM, so they are copied in row blocks and the
    destination datasets grow as they go.
    """
    g = src[name]
    assert g.attrs['encoding-type'] == 'csr_matrix', (name, dict(g.attrs))
    n_rows = g.attrs['shape'][0]
    old_to_new = np.full(g.attrs['shape'][1], -1, dtype=np.int64)
    old_to_new[keep_idx] = np.arange(len(keep_idx), dtype=np.int64)

    out = dst.create_group(name)
    out.attrs['encoding-type'] = 'csr_matrix'
    out.attrs['encoding-version'] = '0.1.0'
    out.attrs['shape'] = np.array([n_rows, n_cols], dtype='int64')
    d_data = out.create_dataset('data', shape=(0,), maxshape=(None,), dtype='float32',
                                chunks=(2 ** 20,), compression='gzip', compression_opts=1)
    d_ind = out.create_dataset('indices', shape=(0,), maxshape=(None,), dtype='int32',
                               chunks=(2 ** 20,), compression='gzip', compression_opts=1)
    indptr = np.zeros(n_rows + 1, dtype='int64')

    indptr_src = g['indptr'][:]
    written = 0
    for start in range(0, n_rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, n_rows)
        lo, hi = int(indptr_src[start]), int(indptr_src[stop])
        data = g['data'][lo:hi]
        ind = g['indices'][lo:hi]
        new_ind = old_to_new[ind]
        mask = new_ind >= 0
        # per-row kept counts, via a cumulative sum so that empty rows are handled correctly
        # (np.add.reduceat repeats the previous row's value for an empty range)
        offsets = (indptr_src[start:stop + 1] - lo).astype('int64')
        cs = np.concatenate(([0], np.cumsum(mask, dtype='int64')))
        counts = cs[offsets[1:]] - cs[offsets[:-1]]
        keep_data = data[mask].astype('float32', copy=False)
        keep_ind = new_ind[mask].astype('int32', copy=False)
        d_data.resize((written + keep_data.size,))
        d_ind.resize((written + keep_ind.size,))
        d_data[written:written + keep_data.size] = keep_data
        d_ind[written:written + keep_ind.size] = keep_ind
        written += keep_data.size
        indptr[start + 1:stop + 1] = np.cumsum(counts) + indptr[start]
        print(f'    {name}: rows {stop:,}/{n_rows:,}, {written:,} non-zeros', flush=True)
    out.create_dataset('indptr', data=indptr, compression='gzip', compression_opts=1)
    return written


def _mtx(path):
    """The per-sample matrices are written gzipped; accept either spelling."""
    return path + '.gz' if os.path.exists(path + '.gz') else path


def stream_raw_from_samples(raw_grp, root, ann, kept_symbols, obs_names, cell_index):
    """Assemble raw.X from the per-sample submitter count matrices, in atlas cell order.

    Each sample contributes the cells named in its decontx_barcodes.tsv, which merge_samples.py
    shows are the atlas cells for that sample and in that order; the assertion below enforces it
    rather than trusting it. Genes are mapped to the submission's gene order by symbol, and a gene
    absent from a library is left at zero, which is what merge_samples.py does when building the
    atlas, so the zero-filling here matches the analysed matrix.
    """
    import scipy.io as sio

    n_cols = len(kept_symbols)
    data = raw_grp.create_dataset('X_data', shape=(0,), maxshape=(None,), dtype='float32',
                                  chunks=(2 ** 20,), compression='gzip')
    ind = raw_grp.create_dataset('X_indices', shape=(0,), maxshape=(None,), dtype='int32',
                                 chunks=(2 ** 20,), compression='gzip')
    indptr = [0]
    written = 0
    for n, (_, r) in enumerate(ann.iterrows(), 1):
        d = f"{root}/{SAMPLES}/{r['sample']}"
        genes = pd.read_csv(f'{d}/genes.tsv', header=None)[0].values
        bc_all = pd.read_csv(f'{d}/barcodes.tsv', header=None)[0].values
        bc = pd.read_csv(f'{d}/decontx_barcodes.tsv', header=None)[0].values
        expect = obs_names[cell_index[r['sample']]]
        if not np.array_equal(np.asarray(bc, dtype=str), np.asarray(expect, dtype=str)):
            raise SystemExit(f"{r['sample']}: decontx_barcodes do not match the atlas cells")

        M = sio.mmread(_mtx(f'{d}/matrix.mtx')).T.tocsr()
        M = M[pd.Index(bc_all).get_indexer(bc)]

        gi = pd.Index(genes).get_indexer(kept_symbols)      # -1 = absent from this library
        have = gi >= 0
        col_of = np.full(len(genes), -1, dtype='int64')
        col_of[gi[have]] = np.where(have)[0]
        new_ind = col_of[M.indices]
        mask = new_ind >= 0

        ip = M.indptr.astype('int64')
        cs = np.concatenate(([0], np.cumsum(mask, dtype='int64')))
        counts = cs[ip[1:]] - cs[ip[:-1]]
        kd = M.data[mask].astype('float32')
        ki = new_ind[mask].astype('int32')

        data.resize(written + kd.size, axis=0); data[written:written + kd.size] = kd
        ind.resize(written + ki.size, axis=0); ind[written:written + ki.size] = ki
        written += kd.size
        indptr.extend((indptr[-1] + np.cumsum(counts)).tolist())
        if n % 10 == 0 or n == len(ann):
            print(f'    raw counts: {n}/{len(ann)} samples, {written:,} non-zeros', flush=True)

    raw_grp.create_dataset('X_indptr', data=np.array(indptr, dtype='int64'),
                           compression='gzip')
    X = raw_grp.create_group('X')
    X.attrs['encoding-type'] = 'csr_matrix'
    X.attrs['encoding-version'] = '0.1.0'
    X.attrs['shape'] = np.array([len(indptr) - 1, n_cols], dtype='int64')
    for a, b in (('X_data', 'data'), ('X_indices', 'indices'), ('X_indptr', 'indptr')):
        raw_grp.move(a, f'X/{b}')
    return written


def build_obs(obs, omap):
    """Schema obs fields, from the atlas metadata and the curated mapping."""
    o = obs.copy()
    sub = o['subtype'].astype(str).map(lambda s: SUBTYPE_CANON.get(s, 'none'))
    tis = o['tissue'].astype(str)
    cond = o['condition'].astype(str)

    disease = pd.Series(NORMAL, index=o.index, dtype=object)
    is_tumour = tis.isin(TUMOUR_TISSUES)
    disease[is_tumour] = sub[is_tumour].map(DISEASE_BY_SUBTYPE).fillna('MONDO:0005075')
    # anaplastic samples are recorded by condition, not always by subtype
    disease[is_tumour & (cond == 'ATC')] = 'MONDO:0006468'
    # goiter nodules are diseased benign tissue and carry their own term
    disease[(cond == 'goiter') & tis.isin({'primary', 'benign_nodule'})] = 'MONDO:0005397'

    new = pd.DataFrame(index=o.index)
    new['cell_type_ontology_term_id'] = o['cell_state_l1'].astype(str).map(omap['cell_type'])
    new['tissue_ontology_term_id'] = tis.map(omap['tissue'])
    new['tissue_type'] = 'tissue'
    new['disease_ontology_term_id'] = disease
    new['assay_ontology_term_id'] = o['dataset'].astype(str).map(omap['assay'])
    new['suspension_type'] = 'cell'
    new['is_primary_data'] = False
    new['donor_id'] = np.where(o['pooled'].to_numpy(), 'pooled', o['patient'].astype(str))
    new['sex_ontology_term_id'] = 'unknown'
    new['development_stage_ontology_term_id'] = 'unknown'
    new['self_reported_ethnicity_ontology_term_id'] = 'unknown'

    missing = {c: int(new[c].isna().sum()) for c in new.columns if new[c].isna().any()}
    if missing:
        raise SystemExit(f'unmapped values left in obs: {missing}')
    return new, sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT,
                    help='tree holding data/processed and results (default: the repository)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--gene-reference', default=None,
                    help="path to cellxgene_schema's genes_homo_sapiens.csv.gz")
    ap.add_argument('--dry-run', action='store_true',
                    help='build and report the metadata without reading or writing the matrices')
    args = ap.parse_args()
    args.out = args.out or f'{args.root}/results/v5_deposition'
    os.makedirs(args.out, exist_ok=True)

    omap = load_map()
    check_terms([v for d in omap.values() for v in d.values()]
                + list(DISEASE_BY_SUBTYPE.values()) + [NORMAL, 'MONDO:0005397'])
    print(f'ontology map: {sum(len(v) for v in omap.values())} entries, all terms valid')

    atlas = f'{args.root}/{ATLAS}'
    print(f'reading {atlas} ...', flush=True)
    A = ad.read_h5ad(atlas, backed='r') if args.dry_run else ad.read_h5ad(atlas)
    print(f'  {A.n_obs:,} cells x {A.n_vars:,} genes')

    # ---------------------------------------------------------------- obs
    schema_obs, subtype_canon = build_obs(A.obs, omap)

    states = pd.read_csv(f'{args.root}/{STATE_LABELS}', sep='\t', index_col=0)
    pop = pd.read_csv(f'{args.root}/{POP_MAP}', sep='\t')
    tiers = pd.read_csv(f'{args.root}/{TIERS}', sep='\t')
    state_col = 'state_v2' if 'state_v2' in states.columns else states.columns[0]
    s = states[state_col].reindex(A.obs_names)
    pop_by_state = dict(zip(pop['state'], pop['population']))
    # 'tier' is the curated tier; 'tier_original' is the pre-curation one and must not be used here
    tier_by_state = dict(zip(tiers['state'], tiers['tier']))

    bio = pd.DataFrame(index=A.obs_names)
    bio['cellular_state'] = s.fillna('unassigned').astype(str)
    bio['state_tier'] = bio['cellular_state'].map(tier_by_state).fillna('unassigned').astype(str)
    # the 103 states the manuscript reports are exactly those at tier 'robust'
    bio['state_reported'] = bio['state_tier'].eq('robust')
    # population_mapping_final covers the 87 microenvironmental states; the 16 malignant states are
    # reported at state level and have no population, which is stated rather than left blank
    malignant = bio['cellular_state'].str.startswith('Malignant')
    bio['population'] = bio['cellular_state'].map(pop_by_state)
    bio.loc[malignant & bio['population'].isna(), 'population'] = 'not applicable (malignant)'
    bio['population'] = bio['population'].fillna('unassigned').astype(str)
    bio['compartment'] = A.obs['compartment'].astype(str)
    bio['histology'] = subtype_canon.values
    # 'tissue' is reserved: CELLxGENE derives it from tissue_ontology_term_id. The atlas column of
    # that name records the sampling context, which is a different variable, so it is renamed.
    bio['sample_site'] = A.obs['tissue'].astype(str)
    n_rep = int(bio['state_reported'].sum())
    print(f'  cellular_state: {int((bio.cellular_state != "unassigned").sum()):,} cells labelled, '
          f'{bio.cellular_state.nunique() - 1} states on disk, '
          f'{bio.loc[bio.state_reported, "cellular_state"].nunique()} at tier robust '
          f'covering {n_rep:,} cells')
    print(f'  population: {int((bio.population.isin(["unassigned", "not applicable (malignant)"]) == False).sum()):,} '
          f'cells across {bio.loc[~bio.population.isin(["unassigned", "not applicable (malignant)"]), "population"].nunique()} populations')

    keep_obs = [c for c in A.obs.columns
                if c not in DROP_OBS
                and c not in {'subtype', 'cell_state_l1', 'patient', 'pooled', 'tissue'}
                and c not in bio.columns and c not in schema_obs.columns]
    obs = pd.concat([schema_obs, bio, A.obs[keep_obs]], axis=1)
    for c in obs.columns:
        if obs[c].dtype == object:
            obs[c] = obs[c].astype('category')
    obs['is_primary_data'] = obs['is_primary_data'].astype(bool)
    clash = [c for c in obs.columns if c in RESERVED_OBS]
    if clash:
        raise SystemExit(f'obs carries names CELLxGENE derives itself: {clash}')

    # ---------------------------------------------------------------- var
    mapping, gene_table = gene_id_table(list(A.var_names),
                                        gene_reference_path(args.gene_reference))
    gene_table.to_csv(f'{args.out}/table_gene_id_mapping.tsv', sep='\t', index=False)
    kept = [g for g in A.var_names if g in mapping]
    print(f'  genes: {len(kept):,} of {A.n_vars:,} mapped to Ensembl '
          f'({A.n_vars - len(kept)} dropped; see table_gene_id_mapping.tsv)')

    if args.dry_run:
        obs.to_csv(f'{args.out}/table_submission_obs_preview.tsv.gz', sep='\t')
        print(f'dry run: obs and gene table written to {args.out}')
        return

    # ---------------------------------------------------------------- object
    # The metadata object is written first with an empty matrix, then X and raw/X are streamed in.
    import h5py
    import anndata.io as aio

    # Cell order for the raw reassembly: the sample sheet drives it, and each sample's cells are a
    # contiguous block of obs in that order. Both facts are asserted rather than assumed.
    ann = pd.read_csv(f'{args.root}/{ANN_V3}', sep='\t')
    obs_names = np.asarray(A.obs_names, dtype=str)
    samp = np.asarray(A.obs['sample'], dtype=str)
    cell_index = {}
    for name in ann['sample']:
        pos = np.flatnonzero(samp == name)
        if pos.size == 0:
            raise SystemExit(f'{name}: the sample sheet names a sample absent from the atlas')
        if pos.size != pos[-1] - pos[0] + 1:
            raise SystemExit(f'{name}: the atlas cells for this sample are not contiguous')
        cell_index[name] = slice(pos[0], pos[-1] + 1)
    if sum(s.stop - s.start for s in cell_index.values()) != A.n_obs:
        raise SystemExit('the sample sheet does not account for every atlas cell')

    keep_idx = np.array([A.var_names.get_loc(g) for g in kept], dtype=np.int64)
    var = pd.DataFrame({'feature_is_filtered': False},
                       index=pd.Index([mapping[g] for g in kept]))
    obsm = {'X_umap': np.asarray(A.obsm['X_umap'], dtype='float32'),
            'X_harmony_sample': np.asarray(A.obsm['X_harmony_sample'], dtype='float32')}
    uns = {'title': TITLE,
           'organism_ontology_term_id': 'NCBITaxon:9606',
           'default_embedding': 'X_umap',
           'batch_condition': ['dataset', 'sample']}
    src_path = atlas
    del A

    out = f'{args.out}/thyroid_atlas_cellxgene_schema{SCHEMA_VERSION.replace(".", "")}.h5ad'
    print(f'writing metadata to {out} ...', flush=True)
    shell = ad.AnnData(X=None, obs=obs, var=var, obsm=obsm, uns=uns,
                       shape=(len(obs), len(var)))
    shell.write_h5ad(out, compression='gzip')
    del shell

    with h5py.File(src_path, 'r') as src, h5py.File(out, 'a') as dst:
        if 'X' in dst:
            del dst['X']
        print('  streaming X (log-normalised) ...', flush=True)
        nz_x = copy_csr_subset(src, dst, 'X', keep_idx, len(kept))
        print('  assembling raw counts from the per-sample matrices ...', flush=True)
        raw = dst.create_group('raw')
        raw.attrs['encoding-type'] = 'raw'
        raw.attrs['encoding-version'] = '0.1.0'
        nz_r = stream_raw_from_samples(raw, args.root, ann, kept, obs_names, cell_index)
        aio.write_elem(raw, 'var', var[[]])

    print(f'done: {len(obs):,} cells x {len(kept):,} genes; '
          f'X {nz_x:,} non-zeros, raw {nz_r:,}; {os.path.getsize(out) / 1e9:.2f} GB')
    print(f'validate with:  cellxgene-schema validate {out}')


if __name__ == '__main__':
    main()
