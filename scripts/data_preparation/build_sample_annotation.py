"""Harmonised sample sheet for the expanded thyroid single-cell atlas.

Keeps every v2 row (4 datasets) and adds the newly downloaded GEO series. Sample-to-file matching uses the GSM
accession from each series matrix (never file order). New columns:
  condition   PTC | PTC_HT (with Hashimoto's) | ATC | goiter | normal_donor | thymic_ca_normal
  platform    10x | BD_Rhapsody | BD_WTA | Microwell-seq
  enrichment  whole | thyrocyte-labelled (submitter states 'thyroid cells'; checked after annotation)
  treated     True if systemic therapy before sampling (BRAF/MEK or immunotherapy) or recurrent after RAI
  pooled      True if several patients were pooled into one library without demultiplexing (patient unknown)
  reader, file  how to load the counts
Excluded on purpose (listed in results/dataset_census/inclusion_table.tsv): cell lines (GSE193581 P1-P9, GSE349059),
FNA CD45+ immune-only libraries (GSE218743, used separately as single-cell FNA reference), Visium spots (GSE250521).
"""
import os, gzip, glob, re
import pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW = f'{ROOT}/data/raw'
old = pd.read_csv(f'{RAW}/annotations/sample_annotation.tsv', sep='\t')
old['platform'] = old.dataset.map({'GSE274674': 'BD_Rhapsody'}).fillna('10x')
old['condition'] = 'PTC'; old['enrichment'] = 'whole'; old['pooled'] = False
old['treated'] = old.tissue.isin(['LN_met_recurrent', 'distant_met'])
old['reader'] = 'v2'; old['file'] = ''


def gsm_titles(g):
    f = glob.glob(f'{RAW}/{g}/matrix/*series_matrix.txt.gz')[0]; acc = tit = None
    for line in gzip.open(f, 'rt', errors='ignore'):
        if line.startswith('!Sample_geo_accession'): acc = [x.strip('"\n') for x in line.split('\t')[1:]]
        if line.startswith('!Sample_title'): tit = [x.strip('"\n') for x in line.split('\t')[1:]]
        if line.startswith('!series_matrix_table_begin'): break
    return dict(zip(acc, tit))


def ffile(g, gsm, pat):
    hits = glob.glob(f'{RAW}/{g}/extracted/{gsm}_{pat}')
    return hits[0] if hits else ''


rows = []
def add(**k):
    base = dict(N_stage='NA', N_binary='NA', T_stage='NA', ETE='NA', subtype='NA', notes='', gsm_file_prefix='',
                enrichment='whole', pooled=False, treated=False)
    base.update(k); rows.append(base)

# GSE313389 - paired tumour + lymph node per patient (10x h5); all patients node-positive by design
for gsm, t in gsm_titles('GSE313389').items():
    f = ffile('GSE313389', gsm, '*.h5'); code = re.search(r'GSM\d+_(\d+[AB])_', os.path.basename(f)).group(1)
    pid = code[:-1]; sub = t.split(',')[1].strip()
    add(dataset='GSE313389', sample=f'G313389_{code}', patient=f'GSE313389_P{pid}', tissue='primary' if code.endswith('A') else 'LN_met',
        N_stage='N1', N_binary='N1', subtype=sub, condition='ATC' if 'Anaplastic' in sub else 'PTC', platform='10x', reader='h5', file=f,
        notes=t)
# GSE241184 - one 17-year-old patient: tumour, adjacent normal, LN metastasis (10x mtx)
for gsm, t in gsm_titles('GSE241184').items():
    f = glob.glob(f'{RAW}/GSE241184/extracted/{gsm}_*_matrix.mtx.gz')[0]; nm = os.path.basename(f).split('_matrix')[0]
    tis = 'LN_met' if 'Lymph' in nm else ('paratumor' if 'Normal' in nm else 'primary')
    add(dataset='GSE241184', sample=f'G241184_{tis}', patient='GSE241184_P1', tissue=tis, N_stage='N1', N_binary='N1',
        condition='PTC', platform='10x', reader='mtx', file=f.replace('_matrix.mtx.gz', ''), notes=t)
# GSE250521 - scRNA only (normal, PTC, locally advanced PTC); each library a different patient
for gsm, t in gsm_titles('GSE250521').items():
    if 'scRNAseq' not in t: continue
    nm = t.split(',')[0]; f = glob.glob(f'{RAW}/GSE250521/extracted/{gsm}_*_sc_matrix.mtx.gz')[0]
    add(dataset='GSE250521', sample=f'G250521_{nm}', patient=f'GSE250521_{nm}', tissue='normal' if nm.startswith('N') else 'primary',
        ETE='yes' if nm.startswith('LPTC') else 'NA', subtype='locally advanced' if nm.startswith('LPTC') else 'NA',
        condition='normal_donor' if nm.startswith('N') else 'PTC', platform='10x', reader='mtx', file=f.replace('_matrix.mtx.gz', ''), notes=t)
# GSE193581 - surgical tissue only (cell lines P1-P9 excluded); UMI tables genes x cells
for gsm, t in gsm_titles('GSE193581').items():
    f = ffile('GSE193581', gsm, '*_UMI.txt.gz')
    if not f: continue
    nm = t.strip(); num = re.sub(r'\D', '', nm); kind = re.sub(r'\d', '', nm)
    cond = {'PTC': 'PTC', 'ATC': 'ATC'}.get(kind, 'PTC' if num in ('03', '07', '20', '21') else ('ATC' if num == '18' else 'thymic_ca_normal'))
    add(dataset='GSE193581', sample=f'G193581_{nm}', patient=f'GSE193581_P{num}', tissue='paratumor' if kind == 'NORM' else 'primary',
        condition=cond, platform='10x', reader='table_gxc', file=f, treated=num in ('03', '08'),
        notes=t + ('; treated BRAF/MEK or immunotherapy before surgery' if num in ('03', '08') else ''))
# GSE232237 - PTC and ATC, submitter labels 'thyroid cells'
for gsm, t in gsm_titles('GSE232237').items():
    nm = t.split(',')[0]; f = ffile('GSE232237', gsm, '*.count.tsv.gz')
    add(dataset='GSE232237', sample=f'G232237_{nm}', patient=f'GSE232237_{nm}', tissue='primary', condition='ATC' if nm.startswith('AT') else 'PTC',
        platform='10x', reader='table_gxc', file=f, enrichment='thyrocyte-labelled', notes=t)
# GSE163203 - Microwell-seq, PTC with / without Hashimoto's thyroiditis (+ 2 adjacent normal)
for gsm, t in gsm_titles('GSE163203').items():
    for f in sorted(glob.glob(f'{RAW}/GSE163203/extracted/{gsm}_*_dge.txt.gz')):
        nm = os.path.basename(f).split('_', 1)[1].replace('_dge.txt.gz', ''); pid = re.search(r'_(\d+)', nm).group(1)
        add(dataset='GSE163203', sample=f'G163203_{nm}', patient=f'GSE163203_P{pid}', tissue='paratumor' if nm.startswith('Adj') else 'primary',
            condition='PTC_HT' if 'withHT' in nm else 'PTC', platform='Microwell-seq', reader='table_gxc', file=f, notes=t)
# GSE158291 - BD WTA, pooled libraries (male PTC, female PTC, goiter); patients not demultiplexed
for gsm, t in gsm_titles('GSE158291').items():
    f = ffile('GSE158291', gsm, '*_Expression_Data.st.txt.gz'); nm = os.path.basename(f).split('_')[1].split('-')[0]
    add(dataset='GSE158291', sample=f'G158291_{nm}', patient=f'GSE158291_pool_{nm}', tissue='benign_nodule' if nm == 'nodule' else 'primary',
        condition='goiter' if nm == 'nodule' else 'PTC', platform='BD_WTA', reader='bd_long', file=f, pooled=True, notes=t)
# GSE182416 - normal thyroid from 7 patients (one combined table; split by orig.ident)
meta = pd.read_csv(f'{RAW}/GSE182416/suppl/GSE182416_Thyroid_normal_7samples_metadata.txt.gz', sep='\t', index_col=0)
for oi, nn in meta.groupby('orig.ident').orig_ident_new.first().items() if 'orig_ident_new' in meta else meta.groupby('orig.ident')['orig.ident_new'].first().items():
    add(dataset='GSE182416', sample=f'G182416_{oi}', patient=f'GSE182416_{oi}', tissue='paratumor', condition='PTC' if oi != 'Thy01' else 'adenoma_normal',
        platform='10x', reader='combined_gxc', file=f'{RAW}/GSE182416/suppl/GSE182416_Thyroid_normal_7samples_54726cells_raw_count.txt.gz|{oi}',
        notes=f'{nn}; normal thyroid from a patient with ' + ('follicular adenoma' if oi == 'Thy01' else 'classical PTC'))

new = pd.DataFrame(rows)
# GSE163203 (Microwell-seq) excluded after inspection: median ~180 UMI and ~130 genes per barcode (top-10,000
# barcodes exported, mostly near-empty); <10% of barcodes reach the atlas-wide floor of 200 genes / 500 UMI
new = new[new.dataset != 'GSE163203']
A = pd.concat([old, new], ignore_index=True)[list(old.columns)]
assert A['sample'].is_unique
A.to_csv(f'{RAW}/annotations/sample_annotation_v3.tsv', sep='\t', index=False)
print(A.groupby(['dataset', 'condition', 'tissue']).size().to_string())
print('samples', len(A), 'patients', A.patient.nunique(), 'missing files', (new.file == '').sum())
