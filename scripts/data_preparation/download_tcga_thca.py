"""TCGA-THCA expression, clinical annotation and the published reference tables.

Downloads, each skipped when its output already exists:

  data/raw/TCGA_THCA/tcga_thca_tpm.tsv.gz          STAR TPM, primary tumour / normal / metastatic
  data/raw/TCGA_THCA/tcga_thca_counts.tsv.gz       the matching unstranded counts
  data/raw/TCGA_THCA/tcga_genes.tsv                gene id, symbol and biotype
  data/raw/TCGA_THCA/tcga_samples.tsv              the GDC file manifest, by sample
  data/raw/TCGA_THCA/cbio_thca_tcga_{patient,sample}.tsv
                                                   clinical attributes (stage, pN, histology, age, sex)
  data/raw/TCGA_THCA/cbio_driver_mutations.json    BRAF, HRAS, KRAS and NRAS mutation calls
  data/raw/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv
                                                   the 2014 publication's own sample scores, including
                                                   the BRAF-RAS score used as the primary subtype axis
  data/raw/TCGA_THCA_fusions/thca_pancan_structural_variants.json
                                                   PanCanAtlas structural variants, for kinase fusions

Expression comes from the GDC API, everything else from the cBioPortal API. The ABSOLUTE purity
calls are not available through either and are listed in download_reference_data.sh.

About 3 GB is downloaded; assembling the matrices needs roughly 8 GB of memory.
"""
import json, urllib.request, tarfile, io, os, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.abspath(os.path.join(HERE, '..', '..', 'data', 'raw'))
CBIO = 'https://www.cbioportal.org/api'
os.makedirs(f'{RAW}/TCGA_THCA', exist_ok=True)
os.chdir(f'{RAW}/TCGA_THCA')


def get(u): return json.load(urllib.request.urlopen(u))


def post(path, body):
    """cBioPortal POST endpoint, returning the parsed response."""
    req = urllib.request.Request(f'{CBIO}/{path}', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=600))


def pivot_clinical(records, key):
    """cBioPortal clinical-data records -> one row per entity, one column per attribute."""
    df = pd.DataFrame(records)
    return df.pivot_table(index=key, columns='clinicalAttributeId', values='value', aggfunc='first'), df


# clinical data (cBioPortal thca_tcga study)
for kind in ['PATIENT', 'SAMPLE']:
    if os.path.exists(f'cbio_thca_tcga_{kind.lower()}.tsv'): continue
    key = 'patientId' if kind == 'PATIENT' else 'sampleId'
    w, df = pivot_clinical(get(f'{CBIO}/studies/thca_tcga/clinical-data'
                               f'?clinicalDataType={kind}&projection=SUMMARY&pageSize=100000'), key)
    if kind == 'SAMPLE': w['patientId'] = df.groupby('sampleId')['patientId'].first()
    w.to_csv(f'cbio_thca_tcga_{kind.lower()}.tsv', sep='\t')

# Driver mutations: BRAF (673), HRAS (3265), KRAS (3845) and NRAS (4893). tcga_data.drivers() takes
# the BRAF V600E patients and the RAS patients with a G12, G13 or Q61 hotspot from this file.
if not os.path.exists('cbio_driver_mutations.json'):
    mut = post('molecular-profiles/thca_tcga_mutations/mutations/fetch'
               '?sampleListId=thca_tcga_sequenced&projection=DETAILED',
               {'entrezGeneIds': [673, 3265, 3845, 4893], 'sampleListId': 'thca_tcga_sequenced'})
    json.dump(mut, open('cbio_driver_mutations.json', 'w'))
    print('driver mutation calls', len(mut))

# The 2014 publication's own sample-level scores. The analysis reads BRAFV600E_RAF_SCORE (the
# BRAF-RAS score; cBioPortal's display name says RAF but the attribute is the BRS of that paper),
# BRAFV600E_RAS, DIFFERENTIATION_SCORE, ERK_SCORE and PURITY. Every attribute the study publishes is
# written out, which is a superset of those; the loaders select by name.
os.makedirs(f'{RAW}/TCGA_THCA_pub', exist_ok=True)
if not os.path.exists(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv'):
    w, _ = pivot_clinical(get(f'{CBIO}/studies/thca_tcga_pub/clinical-data'
                              '?clinicalDataType=SAMPLE&projection=SUMMARY&pageSize=100000'), 'sampleId')
    w.to_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t')
    print('published sample scores', w.shape)

# PanCanAtlas structural variants, used only to identify patients with a kinase fusion.
os.makedirs(f'{RAW}/TCGA_THCA_fusions', exist_ok=True)
if not os.path.exists(f'{RAW}/TCGA_THCA_fusions/thca_pancan_structural_variants.json'):
    sv = post('structural-variant/fetch',
              {'molecularProfileIds': ['thca_tcga_pan_can_atlas_2018_structural_variants']})
    json.dump(sv, open(f'{RAW}/TCGA_THCA_fusions/thca_pancan_structural_variants.json', 'w'))
    print('structural variants', len(sv))
# GDC manifest of STAR count files
if not os.path.exists('gdc_star_manifest.tsv'):
    filt = {"op": "and", "content": [{"op": "=", "content": {"field": "cases.project.project_id", "value": "TCGA-THCA"}},
            {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}},
            {"op": "=", "content": {"field": "analysis.workflow_type", "value": "STAR - Counts"}}]}
    req = urllib.request.Request("https://api.gdc.cancer.gov/files", data=json.dumps({"filters": filt, "fields": "file_id,file_name,cases.submitter_id,cases.samples.submitter_id,cases.samples.sample_type", "size": 2000, "format": "TSV"}).encode(), headers={"Content-Type": "application/json"})
    open('gdc_star_manifest.tsv', 'wb').write(urllib.request.urlopen(req).read())
man = pd.read_csv('gdc_star_manifest.tsv', sep='\t')
man.columns = ['sample_type','sample','patient','file_id','file_name','id']
man = man[man.sample_type.isin(['Primary Tumor','Solid Tissue Normal','Metastatic'])]
os.makedirs('star', exist_ok=True)
todo = [f for f in man.file_id if not os.path.exists(f'star/{f}.tsv')]
for i in range(0, len(todo), 50):
    ids = todo[i:i+50]
    req = urllib.request.Request("https://api.gdc.cancer.gov/data", data=json.dumps({"ids": ids}).encode(), headers={"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            buf = io.BytesIO(urllib.request.urlopen(req, timeout=600).read()); break
        except Exception as e:
            print('retry', attempt, e, flush=True); import time; time.sleep(10)
    with tarfile.open(fileobj=buf, mode='r:gz') as t:
        for m in t.getmembers():
            if m.name.endswith('.tsv'):
                fid = m.name.split('/')[0]
                open(f'star/{fid}.tsv', 'wb').write(t.extractfile(m).read())
    print(f'{i+len(ids)}/{len(todo)}', flush=True)
tpm, cnt = {}, {}
for _, r in man.iterrows():
    df = pd.read_csv(f'star/{r.file_id}.tsv', sep='\t', comment='#')
    df = df[df.gene_id.str.startswith('ENSG')]
    if 'genes' not in dir():
        genes = df[['gene_id','gene_name','gene_type']].set_index('gene_id')
    tpm[r['sample']] = df.set_index('gene_id')['tpm_unstranded']
    cnt[r['sample']] = df.set_index('gene_id')['unstranded']
pd.DataFrame(tpm).to_csv('tcga_thca_tpm.tsv.gz', sep='\t')
pd.DataFrame(cnt).to_csv('tcga_thca_counts.tsv.gz', sep='\t')
genes.to_csv('tcga_genes.tsv', sep='\t')
man.to_csv('tcga_samples.tsv', sep='\t', index=False)
print('done', len(tpm))
