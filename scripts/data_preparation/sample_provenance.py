"""Provenance of every sample/patient assignment, and a duplicate screen across datasets.

A  GEO metadata for all 11 discovery + 6 external datasets is parsed from the cached series-matrix /
   SOFT family files (data/raw/<GSE>/geo_series_matrix.txt.gz or geo_family.soft.gz, fetched 21 Dec 2026).
   For every sample the GSM accession, GEO sample title and sample characteristics are recorded, and the
   patient assignment used by the atlas is classified by the evidence that supports it:
     'GEO sample title'      the GEO title names the sample/patient the annotation uses
     'GEO characteristics'   a characteristics field names it
     'publication supplement' the assignment comes from a supplementary table held locally
     'inferred'              neither; assignment rests on file order
B  GSE281736 is checked in detail against Table S1 of its publication (Guo et al., Adv Sci 2025;12:e17672,
   PMID 40719066; Supporting Information file ADVS-12-e17672-s008.docx, held locally under
   data/raw/annotations/wang2025/). TNM, ETE and histological subtype are compared patient by patient.
C  Study sources: datasets are grouped by PubMed ID and BioProject, so that 'n datasets' and
   'n independent study sources' can both be reported correctly.
D  Duplicate screen: cell-barcode sets of all 139 processed libraries are compared pairwise (Jaccard).
   10x libraries drawn from the same whitelist share barcodes by chance, so the expected overlap under
   independence is computed per pair and the ratio observed/expected is reported; a true re-deposit of the
   same library gives Jaccard near 1. Pairs above JACCARD_FLAG are listed for follow-up.

Output: results/v4_provenance/
"""
import os, re, json, gzip, itertools
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW = f'{ROOT}/data/raw'
OUT = f'{ROOT}/results/v4_provenance'
os.makedirs(OUT, exist_ok=True)

DISCOVERY = ['GSE193581', 'GSE184362', 'GSE281736', 'GSE232237', 'GSE313389', 'GSE250521',
             'GSE274674', 'GSE191288', 'GSE182416', 'GSE241184', 'GSE158291']
EXTERNAL = ['GSE148673', 'GSE224719', 'GSE263784', 'GSE264080', 'GSE266330', 'GSE275233']
JACCARD_FLAG = 0.30            # anything above this is inspected by hand
WHITELIST_10X = 737280         # 10x 3' v3 barcode whitelist size (v2 = 737280 as well for this purpose)


# ---------------------------------------------------------------- A. GEO metadata
def geo_lines(gse):
    """Return the metadata lines of a cached series-matrix or SOFT family file."""
    for name in ('geo_series_matrix.txt.gz', 'geo_family.soft.gz'):
        p = f'{RAW}/{gse}/{name}'
        if os.path.exists(p):
            with gzip.open(p, 'rt', encoding='utf-8', errors='replace') as fh:
                return [ln.rstrip('\n') for ln in fh if ln.startswith('!') or ln.startswith('^')], name
    return [], None


def parse_geo(gse):
    lines, src = geo_lines(gse)
    out = {'dataset': gse, 'metadata_file': src, 'series_title': '', 'pubmed_id': '', 'bioproject': '',
           'relations': [], 'sample_titles': [], 'sample_gsms': [], 'characteristics': {}}
    if not lines:
        return out
    if src == 'geo_series_matrix.txt.gz':
        def vals(tag):
            for ln in lines:
                if ln.startswith(tag + '\t'):
                    return [v.strip('"') for v in ln.split('\t')[1:]]
            return []
        def one(tag):
            v = vals(tag)
            return v[0] if v else ''
        out['series_title'] = one('!Series_title')
        out['pubmed_id'] = one('!Series_pubmed_id')
        out['sample_titles'] = vals('!Sample_title')
        out['sample_gsms'] = vals('!Sample_geo_accession')
        rel = [ln for ln in lines if ln.startswith('!Series_relation')]
        out['relations'] = [r.split('\t', 1)[1].strip('"') for r in rel if '\t' in r]
        ch = {}
        for ln in lines:
            if ln.startswith('!Sample_characteristics_ch1\t'):
                for t, v in zip(out['sample_titles'], [x.strip('"') for x in ln.split('\t')[1:]]):
                    ch.setdefault(t, []).append(v)
        out['characteristics'] = ch
    else:                                      # SOFT family
        cur = None
        for ln in lines:
            if ln.startswith('^SERIES'):
                cur = None
            elif ln.startswith('^SAMPLE'):
                cur = ln.split('=')[1].strip()
                out['sample_gsms'].append(cur)
                out['characteristics'].setdefault(cur, [])
            elif ln.startswith('!Series_title'):
                out['series_title'] = ln.split('=', 1)[1].strip()
            elif ln.startswith('!Series_pubmed_id'):
                out['pubmed_id'] = ln.split('=', 1)[1].strip()
            elif ln.startswith('!Series_relation'):
                out['relations'].append(ln.split('=', 1)[1].strip())
            elif ln.startswith('!Sample_title') and cur:
                out['sample_titles'].append(ln.split('=', 1)[1].strip())
            elif ln.startswith('!Sample_characteristics_ch1') and cur:
                out['characteristics'].setdefault(cur, []).append(ln.split('=', 1)[1].strip())
        # re-key characteristics by title where possible
        if len(out['sample_titles']) == len(out['sample_gsms']):
            out['characteristics'] = {t: out['characteristics'].get(g, [])
                                      for t, g in zip(out['sample_titles'], out['sample_gsms'])}
    for r in out['relations']:
        if 'bioproject' in r.lower():
            out['bioproject'] = r.rsplit('/', 1)[-1]
    return out


GEO = {g: parse_geo(g) for g in DISCOVERY + EXTERNAL}

ann = pd.read_csv(f'{RAW}/annotations/sample_annotation_v3.tsv', sep='\t', keep_default_na=False)
ext = pd.read_csv(f'{ROOT}/results/v3_external/external_sample_annotation.tsv', sep='\t', keep_default_na=False)


def classify(ds, sample, gsm_prefix):
    """What evidence ties this library to the patient the atlas assigns it to?"""
    g = GEO.get(ds, {})
    titles = g.get('sample_titles', [])
    gsm = gsm_prefix.split('_')[0] if gsm_prefix else ''
    # the GEO title naming the sample outright is the strongest evidence
    if sample in titles:
        return 'GEO sample title', (gsm or '')
    norm = lambda s: re.sub(r'[^A-Za-z0-9]', '', str(s)).upper()
    for t in titles:
        if norm(t) == norm(sample):
            return 'GEO sample title (normalised)', (gsm or '')
    for t, ch in g.get('characteristics', {}).items():
        if any(norm(sample) in norm(c) for c in ch):
            return 'GEO characteristics', (gsm or '')
    if gsm and gsm in g.get('sample_gsms', []):
        return 'GSM accession in filename', gsm
    return 'inferred', (gsm or '')


rows = []
for _, r in ann.iterrows():
    ev, gsm = classify(r.dataset, r['sample'], r.gsm_file_prefix)
    rows.append(dict(cohort='discovery', dataset=r.dataset, sample=r['sample'], patient=r.patient,
                     tissue=r.tissue, gsm=gsm, evidence=ev, notes=r.notes))
for _, r in ext.iterrows():
    ev, gsm = classify(r.dataset, r['sample'], '')
    rows.append(dict(cohort='external', dataset=r.dataset, sample=r['sample'], patient=r.patient,
                     tissue=r.tissue, gsm=gsm, evidence=ev, notes=r.get('note', '')))
PROV = pd.DataFrame(rows)
PROV.to_csv(f'{OUT}/table_sample_provenance.tsv', sep='\t', index=False)
print('=== A. provenance of sample -> patient assignment ===')
print(PROV.groupby(['cohort', 'evidence']).size().to_string())
print()
print(PROV.groupby(['dataset', 'evidence']).size().unstack(fill_value=0).to_string())


# ---------------------------------------------------------------- B. GSE281736 against Table S1
def docx_rows(path):
    import zipfile
    with zipfile.ZipFile(path) as z:
        xml = z.read('word/document.xml').decode('utf-8', 'replace')
    out = []
    for row in re.findall(r'<w:tr[ >].*?</w:tr>', xml, re.S):
        cells = [re.sub(r'\s+', ' ', ''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', c))).strip()
                 for c in re.findall(r'<w:tc[ >].*?</w:tc>', row, re.S)]
        if any(cells):
            out.append(cells)
    return out


S1_PATH = f'{RAW}/annotations/wang2025/ADVS-12-e17672-s008.docx'
tbl = docx_rows(S1_PATH)
hdr = next(i for i, r in enumerate(tbl) if r and r[0].strip().lower() == 'sample')
s1 = pd.DataFrame(tbl[hdr + 1:], columns=tbl[hdr])
s1 = s1[s1['Sample'].str.match(r'^(CAYA|ADULT)\s*\d+$', na=False)].copy()
s1['key'] = s1['Sample'].str.replace(r'\s+', '', regex=True).str.upper()
s1 = s1.set_index('key')

SUB = {'classical': 'Classical', 'diffuse_sclerosing': 'DS-PTC'}
chk = []
for _, r in ann[ann.dataset == 'GSE281736'].iterrows():
    key = re.sub(r'[TP]$', '', r['sample']).upper()
    if key not in s1.index:
        chk.append(dict(sample=r['sample'], patient_key=key, field='row', atlas='', paper='NOT FOUND', match=False))
        continue
    p = s1.loc[key]
    tnm = str(p['TNM'])
    m = re.match(r'(T[0-9][a-c]?)(N[0-9][a-c]?)(M[0-9])', tnm.replace(' ', ''))
    paper = {'T_stage': m.group(1) if m else '', 'N_stage': m.group(2) if m else '',
             'ETE': 'yes' if str(p['ETE']).strip().upper() == 'YES' else 'no',
             'subtype': str(p['Subtype']).strip()}
    atlas = {'T_stage': r.T_stage, 'N_stage': r.N_stage, 'ETE': r.ETE,
             'subtype': SUB.get(r.subtype, r.subtype)}
    for f in ['T_stage', 'N_stage', 'ETE', 'subtype']:
        a, b = str(atlas[f]).strip(), str(paper[f]).strip()
        ok = a.upper() == b.upper() or (f == 'T_stage' and b.upper().startswith(a.upper()))
        chk.append(dict(sample=r['sample'], patient_key=key, field=f, atlas=a, paper=b, match=bool(ok)))
CHK = pd.DataFrame(chk)
CHK.to_csv(f'{OUT}/table_gse281736_vs_tableS1.tsv', sep='\t', index=False)
n_bad = int((~CHK.match).sum())
print('\n=== B. GSE281736 vs Table S1 (Guo et al. 2025, PMID 40719066) ===')
print(CHK.pivot_table(index='patient_key', columns='field', values='match', aggfunc='all').to_string())
print(f'mismatches: {n_bad} of {len(CHK)} field comparisons')
print('GEO overall design :', 'six patients' if 'Six patients' in str(GEO["GSE281736"]) else '(see metadata)')


# ---------------------------------------------------------------- C. study sources
src_rows = []
for g in DISCOVERY + EXTERNAL:
    d = GEO[g]
    src_rows.append(dict(dataset=g, cohort='discovery' if g in DISCOVERY else 'external',
                         pubmed_id=d['pubmed_id'], bioproject=d['bioproject'],
                         n_geo_samples=len(d['sample_gsms']), series_title=d['series_title'][:90],
                         relations='; '.join(r for r in d['relations'] if 'BioProject' not in r)[:120]))
SRC = pd.DataFrame(src_rows)
SRC.to_csv(f'{OUT}/table_dataset_sources.tsv', sep='\t', index=False)
print('\n=== C. datasets and study sources ===')
print(SRC.to_string(index=False))
for coh in ['discovery', 'external']:
    s = SRC[SRC.cohort == coh]
    pm = [p for p in s.pubmed_id if p]
    bp = [b for b in s.bioproject if b]
    print(f'{coh}: {len(s)} datasets; {len(set(pm))} distinct PubMed IDs ({len(s) - len(pm)} without one); '
          f'{len(set(bp))} distinct BioProjects')


# ---------------------------------------------------------------- D. duplicate screen on barcodes
def barcode_paths():
    p = {}
    d1 = f'{ROOT}/data/processed/v3/samples'
    for s in sorted(os.listdir(d1)):
        f = f'{d1}/{s}/barcodes.tsv'
        if os.path.exists(f):
            p[('discovery', s)] = f
    d2 = f'{ROOT}/data/processed/v3_external/samples'
    if os.path.isdir(d2):
        for s in sorted(os.listdir(d2)):
            f = f'{d2}/{s}/barcodes.tsv'
            if os.path.exists(f):
                p[('external', s)] = f
    return p


BC = {}
for k, f in barcode_paths().items():
    with open(f) as fh:
        # stored as '<dataset>_<sample>_<barcode>'; keep the barcode itself
        BC[k] = {ln.strip().rsplit('_', 1)[-1].split('-')[0] for ln in fh if ln.strip()}
print(f'\n=== D. duplicate screen: {len(BC)} libraries ===')

keys = sorted(BC)
pairs = []
for a, b in itertools.combinations(keys, 2):
    A, B = BC[a], BC[b]
    if not A or not B:
        continue
    inter = len(A & B)
    union = len(A) + len(B) - inter
    j = inter / union if union else 0.0
    exp = len(A) * len(B) / WHITELIST_10X          # expected shared barcodes if independent
    pairs.append(dict(cohort_a=a[0], sample_a=a[1], cohort_b=b[0], sample_b=b[1],
                      n_a=len(A), n_b=len(B), shared=inter, jaccard=j,
                      expected_shared=exp, obs_over_exp=inter / exp if exp > 0 else np.nan))
P = pd.DataFrame(pairs).sort_values('jaccard', ascending=False)
P.head(200).to_csv(f'{OUT}/table_barcode_overlap_top.tsv', sep='\t', index=False)
P[P.jaccard >= JACCARD_FLAG].to_csv(f'{OUT}/table_barcode_overlap_flagged.tsv', sep='\t', index=False)
print(f'pairs compared: {len(P):,}')
print(f'max Jaccard   : {P.jaccard.max():.3f}')
print(f'flagged (J >= {JACCARD_FLAG}): {int((P.jaccard >= JACCARD_FLAG).sum())}')
print('\ntop 10 pairs by Jaccard:')
print(P.head(10)[['sample_a', 'sample_b', 'n_a', 'n_b', 'shared', 'jaccard', 'obs_over_exp']]
      .round(3).to_string(index=False))

# ---------------------------------------------------------------- E. confirm flagged pairs on expression
import scipy.io as sio

def _mtx(path):
    """Matrix files are stored gzipped to save space; fall back to a plain .mtx if present."""
    import os
    return path + '.gz' if os.path.exists(path + '.gz') else path



def pseudobulk(sample):
    for base in ('v3', 'v3_external'):
        d = f'{ROOT}/data/processed/{base}/samples/{sample}'
        if os.path.isdir(d):
            M = sio.mmread(_mtx(f'{d}/matrix.mtx')).tocsr()
            g = pd.read_csv(f'{d}/genes.tsv', sep='\t', header=None)[0].astype(str).values
            if M.shape[0] == len(g):
                M = M.T
            tot = np.asarray(M.sum(0)).ravel()
            return pd.Series(tot / max(tot.sum(), 1) * 1e6, index=g).groupby(level=0).sum()
    return None


flag = P[P.jaccard >= JACCARD_FLAG]
conf = []
_pb = {}
for _, r in flag.iterrows():
    for s in (r.sample_a, r.sample_b):
        if s not in _pb:
            _pb[s] = pseudobulk(s)
    a, b = _pb[r.sample_a], _pb[r.sample_b]
    if a is None or b is None:
        continue
    cm = a.index.intersection(b.index)
    conf.append(dict(sample_a=r.sample_a, sample_b=r.sample_b, shared=r.shared, jaccard=r.jaccard,
                     obs_over_exp=r.obs_over_exp, genes_compared=len(cm),
                     pseudobulk_r=float(np.corrcoef(np.log1p(a[cm]), np.log1p(b[cm]))[0, 1])))
CONF = pd.DataFrame(conf)
if len(CONF):
    CONF.to_csv(f'{OUT}/table_duplicate_libraries.tsv', sep='\t', index=False)
    print('\n=== E. flagged pairs confirmed on expression ===')
    print(CONF.round(4).to_string(index=False))

# resolution: a duplicated library is kept in the discovery atlas (it defines the states) and
# removed from the external cohort, where re-using it would make the validation circular.
dup_ext = sorted({r.sample_b if r.cohort_b == 'external' else r.sample_a
                  for _, r in flag.iterrows()
                  if 'external' in (r.cohort_a, r.cohort_b)})
dup_ds = sorted({s.split('_')[0] for s in dup_ext})
ext_keep = ext[~ext.apply(lambda r: f'{r.dataset}_{r["sample"]}' in dup_ext, axis=1)]
pd.DataFrame({'external_sample_to_exclude': dup_ext}).to_csv(
    f'{OUT}/table_external_exclusions.tsv', sep='\t', index=False)
# cell counts come from the analysed external cell table, not the pre-doublet QC table
obs = pd.read_csv(f'{ROOT}/results/v3_external/external_cells_obs.tsv.gz', sep='\t',
                  usecols=['dataset', 'sample'])
cells_all = int(len(obs))
cells_drop = int(obs.dataset.isin(dup_ds).sum())
src_ext = SRC[SRC.cohort == 'external']
keep_ds = sorted(set(ext_keep.dataset))
# an independent study source = one publication; a dataset with no linked PubMed ID counts as its own
pm_keep = {p for p in src_ext[src_ext.dataset.isin(keep_ds)].pubmed_id if p}
n_nopm = int((src_ext[src_ext.dataset.isin(keep_ds)].pubmed_id == '').sum())
n_sources_keep = len(pm_keep) + n_nopm
print(f'\nexternal cohort after removing duplicated libraries: '
      f'{len(ext_keep)} samples (was {len(ext)}), {len(keep_ds)} datasets (was {len(EXTERNAL)}), '
      f'{cells_all - cells_drop:,} cells (was {cells_all:,}), '
      f'{n_sources_keep} independent study sources '
      f'({len(pm_keep)} with a publication + {n_nopm} without)')

summary = dict(
    duplicated_library_pairs=int(len(flag)),
    duplicated_external_samples=dup_ext, duplicated_external_datasets=dup_ds,
    external_samples_after_exclusion=int(len(ext_keep)),
    external_datasets_after_exclusion=len(keep_ds),
    external_cells_before=cells_all, external_cells_after=cells_all - cells_drop,
    external_sources_after_exclusion=n_sources_keep,
    n_discovery_datasets=len(DISCOVERY), n_external_datasets=len(EXTERNAL),
    n_discovery_samples=int((PROV.cohort == 'discovery').sum()),
    n_external_samples=int((PROV.cohort == 'external').sum()),
    n_discovery_patients=int(PROV[PROV.cohort == 'discovery'].patient.nunique()),
    provenance_counts={k: int(v) for k, v in PROV.evidence.value_counts().items()},
    gse281736_field_comparisons=int(len(CHK)), gse281736_mismatches=n_bad,
    gse281736_patients=int(ann[ann.dataset == 'GSE281736'].patient.nunique()),
    discovery_distinct_pubmed=int(SRC[SRC.cohort == 'discovery'].pubmed_id.replace('', np.nan).nunique()),
    external_distinct_pubmed=int(SRC[SRC.cohort == 'external'].pubmed_id.replace('', np.nan).nunique()),
    external_distinct_bioproject=int(SRC[SRC.cohort == 'external'].bioproject.replace('', np.nan).nunique()),
    n_libraries_screened=len(BC), max_barcode_jaccard=float(P.jaccard.max()),
    n_pairs_flagged=int((P.jaccard >= JACCARD_FLAG).sum()),
)
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary ===')
print(json.dumps(summary, indent=1))
