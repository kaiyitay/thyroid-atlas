"""Dataset census for Supplementary Table 1: search record and a screening decision for every candidate.

Search (GEO DataSets via NCBI E-utilities, run 2026-12-10; raw hits in results/dataset_census/geo_raw_hits.tsv;
re-run with --refresh, which overwrites that file):
  single_cell  thyroid AND ("single cell" OR "single-cell" OR scRNA-seq OR snRNA-seq OR "single nucleus")
               AND "Homo sapiens"[Organism] AND gse[Entry Type]
  FNA          thyroid AND ("fine needle" OR "fine-needle" OR FNA OR FNAB OR aspirate OR aspirates OR aspiration)
               AND "Homo sapiens"[Organism] AND gse[Entry Type]
Other sources: ArrayExpress/BioStudies (E-MTAB-16876, E-MTAB-14499), GDC/cBioPortal (TCGA-THCA), and bulk PTC
cohorts with nodal annotation identified from GEO and the literature (not a systematic search; see legend).

Eligibility, single-cell atlas: A1 human thyroid tissue (tumour, metastasis, paratumour, benign, normal);
  A2 single-cell/nucleus RNA-seq with deposited counts; A3 follicular-cell-derived disease or normal thyroid;
  A4 primary tissue (no cell lines, organoids, iPSC derivatives or xenografts); A5 not restricted to one sorted
  immune subset; A6 adequate depth (most barcodes >= 200 genes and >= 500 UMI).
Eligibility, FNA arm: F1 human thyroid FNA; F2 genome-wide mRNA measured (not miRNA/methylation, not a masked panel).
Every note below is taken from the GEO/ArrayExpress record or from inspection of the downloaded files.
"""
import os, sys, json, time, urllib.request, urllib.parse
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/dataset_census'
RAW = f'{OUT}/geo_raw_hits.tsv'
Q = {'single_cell': 'thyroid[All Fields] AND ("single cell"[All Fields] OR "single-cell"[All Fields] OR scRNA-seq[All Fields] OR snRNA-seq[All Fields] OR "single nucleus"[All Fields]) AND "Homo sapiens"[Organism] AND gse[Entry Type]',
     'FNA': 'thyroid[All Fields] AND ("fine needle"[All Fields] OR "fine-needle"[All Fields] OR FNA[All Fields] OR FNAB[All Fields] OR aspirate[All Fields] OR aspirates[All Fields] OR aspiration[All Fields]) AND "Homo sapiens"[Organism] AND gse[Entry Type]'}

if '--refresh' in sys.argv:
    E = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
    get = lambda u, p: urllib.request.urlopen(urllib.request.Request(u + '?' + urllib.parse.urlencode(p), headers={'User-Agent': 'research-client'}), timeout=90).read()
    rows = []
    for k, q in Q.items():
        ids = json.loads(get(E + 'esearch.fcgi', dict(db='gds', term=q, retmax=500, retmode='json')))['esearchresult']['idlist']
        for i in range(0, len(ids), 100):
            r = json.loads(get(E + 'esummary.fcgi', dict(db='gds', id=','.join(ids[i:i + 100]), retmode='json')))['result']
            for u in r['uids']:
                d = r[u]
                rows.append(dict(query=k, accession=d['accession'], title=d['title'], n_samples=d['n_samples'], type=d['gdstype'],
                                 platform=d['gpl'], date=d['pdat'], pubmed=';'.join(map(str, d.get('pubmedids', []))),
                                 suppfile=d.get('suppfile', ''), summary=d['summary'][:600]))
            time.sleep(0.4)
    pd.DataFrame(rows).to_csv(RAW, sep='\t', index=False)

INC, EXC, NOTINC, NA = 'Included', 'Excluded', 'Eligible, not included', 'Not analysed'
EXT = 'Included (external validation)'
# Identified as an external cohort member at the search stage, then removed once the barcode screen in
# sample_provenance.py showed its libraries were already in the atlas under another accession.
EXTDUP = 'Excluded after deduplication'
NT = ('A1', 'Not thyroid tissue (search term matched thyroid hormone, another organ or a pan-tissue resource)')
# accession -> (decision, criterion, note, use in this study)
D = {
    # ---------------- included, single-cell atlas
    'GSE184362': (INC, '', '23 samples, 11 patients (primary, paratumour, LN, recurrent LN, distant metastasis); 10x', 'Atlas'),
    'GSE193581': (INC, '', 'Surgical PTC, ATC and paratumour samples used (23 samples, 20 patients); cell-line samples not used; 10x', 'Atlas'),
    'GSE232237': (INC, '', '12 samples (7 PTC, 5 ATC), 12 patients; 10x. The 3 normal thyroids named in the GEO summary are not deposited', 'Atlas'),
    'GSE281736': (INC, '', '12 samples (tumour + paratumour), 6 paediatric/young-adult and adult patients; 10x. Sample-to-patient assignment inferred from GEO sample order', 'Atlas'),
    'GSE313389': (INC, '', '10 samples (5 primary-LN pairs), 5 patients; 10x', 'Atlas'),
    'GSE250521': (INC, '', '9 scRNA-seq samples (6 PTC, 3 normal donors); 10x. Visium sections in the same series not used', 'Atlas'),
    'GSE182416': (INC, '', '7 paratumour/normal thyroid samples (6 PTC, 1 adenoma patient); 10x', 'Atlas'),
    'GSE191288': (INC, '', '7 samples (6 primary, 1 normal), 4 patients; 10x', 'Atlas'),
    'GSE274674': (INC, '', '7 samples (primary, paratumour, LN), 3 patients; BD Rhapsody', 'Atlas'),
    'GSE158291': (INC, '', '3 libraries (male PTC, female PTC, goitre), each pooled from several patients; BD WTA. Excluded from patient-level analyses', 'Atlas'),
    'GSE241184': (INC, '', '3 samples (primary, paratumour, LN), 1 patient; 10x', 'Atlas'),
    'GSE218743': (INC, '', '15 GEO samples; CD45+ cells from thyroid FNA biopsies (Hashimoto thyroiditis, checkpoint-inhibitor thyroiditis, controls); 14,841 cells from 10 libraries after QC', 'Single-cell FNA (immune states)'),
    # ---------------- eligible but not included (identified at the final audit)
    'GSE275233': (EXT, '', 'Human thyroid scRNA-seq from donors aged 25-73 (7 human libraries; remaining 3 are mouse)', 'External single-cell validation (state replication)'),
    'GSE148673': (EXTDUP, '', '5 anaplastic thyroid cancer scRNA-seq libraries (CopyKAT method study; other tumours are breast, pancreas, brain). All five are barcode and expression duplicates of GSE193581 ATC libraries already in the discovery atlas (Jaccard 0.79-0.92, pseudobulk r 0.993-0.999), so they are not independent and were removed from the external cohort', 'None (duplicate of atlas libraries)'),
    'GSE266330': (EXT, '', '2 thyroid-cancer bone metastases (TC_01, TC_02) among 34 bone metastases; primary histology not stated in GEO', 'External single-cell validation (state replication)'),
    'GSE264080': (EXT, '', '4 thyroid carcinoma libraries (fresh-frozen tissue, enzymatic dissociation) in a dissociation-method comparison; histotype not stated', 'External single-cell validation (state replication)'),
    'GSE263784': (EXT, '', '1 thyroid carcinoma library (fresh-frozen tissue, ACME HS fixation) from the same method study; histotype not stated', 'External single-cell validation (state replication)'),
    'GSE224719': (EXT, '', '1 ATC patient from a gamma-delta TCR study: 4 pre-treatment libraries used; 1 post-treatment (TKI, radiotherapy, immunotherapy) library not used', 'External single-cell validation (state replication)'),
    'GSE212890': (EXC, 'A5', 'Pan-cancer NK-cell study; the deposited count matrix contains NK cells only (11 thyroid cancer libraries)', 'None'),
    # ---------------- excluded, single-cell query
    'GSE163203': (EXC, 'A6', 'Microwell-seq, 11 libraries (top 10,000 barcodes each): median 61-491 UMI and 53-286 genes per library; 8.8% of 110,000 barcodes pass 200 genes / 500 UMI (0.5-47% per library)', 'None'),
    'GSE134355': (EXC, 'A6', 'Human Cell Landscape; includes adult thyroid; Microwell-seq, the platform excluded for depth in GSE163203 (depth not checked separately)', 'None'),
    'GSE318583': (EXC, 'A3', 'Medullary thyroid carcinoma (C-cell origin), 1 sample', 'None'),
    'GSE285196': (EXC, 'A5', "Graves' disease: PBMC and intrathyroidal mononuclear cells, BCR-focused (immune cells only)", 'None'),
    'GSE210347': (EXC, 'A2', 'Third-party reanalysis; no new data deposited', 'None'),
    'GSE349059': (EXC, 'A4', 'Bulk RNA-seq of a thyroid cancer cell line (KHM-5M)', 'None'),
    'GSE297164': (EXC, 'A4', 'Bulk RNA-seq of thyroid cancer cell lines', 'None'),
    'GSE235216': (EXC, 'A4', 'Mouse xenografts of human ATC cell lines', 'None'),
    'GSE236309': (EXC, 'A4', 'iPSC-derived thyroid follicular cells', 'None'),
    'GSE236308': (EXC, 'A4', 'iPSC-derived thyroid follicular cells', 'None'),
    'GSE203084': (EXC, 'A4', 'Thyroid organoids', 'None'),
    'GSE181256': (EXC, 'A4', 'Thyroid organoids', 'None'),
    'GSE183964': (EXC, 'A4', 'Thyroid organoids from adult tissue', 'None'),
    'GSE183961': (EXC, 'A4', 'Thyroid organoids from adult tissue', 'None'),
    'GSE275234': (EXC, 'A2', 'Bulk RNA-seq companion of GSE275233', 'None'),
    'GSE310793': (NA, 'A2', 'Bulk RNA-seq of 109 PTC with survival outcomes (not single-cell); nodal annotation not checked', 'None'),
    'GSE213647': (NA, 'A2', 'Bulk RNA-seq of thyroid tumour and normal tissue (632 GEO samples); nodal annotation not checked', 'None'),
    'GSE223765': (NA, 'A2', 'Bulk RNA-seq of thyroid tissue (65 samples), second cohort of GSE213647', 'None'),
    'GSE308145': (EXC, 'A1', 'Single scRNA-seq library for an FFPE spatial-platform benchmark (multi-tissue microarrays)', 'None'),
    'GSE194323': (EXC, 'A1', 'Orbital fibroblasts (thyroid eye disease)', 'None'),
    'GSE194322': (EXC, 'A1', 'Orbital fibroblasts (thyroid eye disease), bulk', 'None'),
    'GSE190773': (EXC, 'A1', 'Parathyroid adenoma', 'None'),
    'GSE212391': (EXC, 'A2', 'DNA methylation', 'None'), 'GSE264438': (EXC, 'A2', 'DNA methylation', 'None'),
    'GSE186458': (EXC, 'A2', 'DNA methylation', 'None'), 'GSE184462': (EXC, 'A2', 'Chromatin accessibility', 'None'),
    'GSE165659': (EXC, 'A2', 'Chromatin accessibility', 'None'), 'GSE61844': (EXC, 'A2', 'DNase hypersensitivity', 'None'),
    # ---------------- FNA query
    'GSE34289': (EXC, 'F2', 'FNAs (Afirma development). Afirma array deposited with all but ~172 genes masked; HuEx CEL files blanked (~1% of core probes non-zero)', 'None'),
    'GSE116196': (EXC, 'F2', 'FNAs; small-RNA (miRNA) sequencing only', 'None'),
    'GSE62054': (EXC, 'F2', 'miRNA microarray, follicular carcinoma vs adenoma', 'None'),
    'GSE192580': (EXC, 'F2', 'Bulk RNA-seq of CD45+ cells from thyroiditis (immune fraction only)', 'None'),
    'GSE138042': (EXC, 'F1', 'Surgical thyroid tumour tissue RNA-seq/miRNA-seq (96 biosamples), not FNA', 'None'),
    'GSE197443': (EXC, 'F1', 'Surgical PTC and paired normal tissue, circRNA-focused total RNA-seq (4 pairs), not FNA', 'None'),
    'GSE53072': (EXC, 'F1', 'Surgical ATC and normal tissue arrays, not FNA', 'None'),
    'GSE197852': (EXC, 'F1', 'Follicular carcinoma vs benign lesions, expression array (10 samples); FNA not stated', 'None'),
    'GSE197860': (EXC, 'F2', 'DNA methylation', 'None'), 'GSE233560': (EXC, 'F2', 'DNA methylation', 'None'),
    'GSE256293': (EXC, 'F2', 'Targeted bisulfite sequencing', 'None'), 'GSE262493': (EXC, 'F2', 'ATAC-seq', 'None'),
}
OTHER = [  # not from the two GEO queries
    dict(accession='E-MTAB-16876', source='ArrayExpress', title='Thyroid nodule FNAs, Affymetrix HTA 2.0', data_type='Bulk mRNA array, FNA',
         decision=INC, criterion='', note='20 FNAs: 6 benign, 6 cancer with nodule missed, 8 cancer with nodule sampled', use='Bulk FNA readout'),
    dict(accession='E-MTAB-14499', source='ArrayExpress', title='A developmental cell atlas of the human thyroid gland', data_type='scRNA-seq',
         decision=EXC, criterion='A1', note='Fetal thyroid, 9-20 post-conception weeks (developmental, not postnatal tissue)', use='None'),
    dict(accession='TCGA-THCA', source='GDC / cBioPortal', title='The Cancer Genome Atlas thyroid carcinoma', data_type='Bulk RNA-seq, surgical tissue',
         decision=INC, criterion='', note='505 primary tumours, one per patient; N stage, ETE, purity, BRAF', use='Invasion association'),
    dict(accession='GSE60542', source='GEO', title='Primary PTC and matched nodal metastases (Affymetrix HG-U133 Plus 2.0)', data_type='Bulk mRNA array, surgical tissue',
         decision=INC, criterion='', note='28 primary PTC (17 N1, 11 N0; matched for stage by design); 17 LN metastasis-primary pairs', use='Invasion replication; FNA tissue reference'),
    dict(accession='GSE153659', source='GEO', title='Next generation sequencing facilitates quantitative analysis of PTC', data_type='Bulk RNA-seq, surgical tissue',
         decision=INC, criterion='', note='24 papillary microcarcinomas (all <= 1 cm; 7 N1, 17 N0; 3 with gross ETE) + 7 paratumour; tumours only used', use='Invasion replication'),
    dict(accession='GSE151179', source='GEO', title='Radioiodine-refractory and -avid PTC (Clariom array)', data_type='Bulk mRNA array, surgical tissue',
         decision=NA, criterion='', note='17 primary PTC, 22 LN metastases (5 synchronous, 17 after radioiodine), 13 non-neoplastic; endpoint is radioiodine response', use='None'),
    dict(accession='GSE317520', source='GEO', title='Multi-region PTC primary and LN metastasis RNA-seq', data_type='Bulk RNA-seq, surgical tissue',
         decision=NA, criterion='', note='Multi-region RNA-seq of 9 patients: 25 primary and 12 LN regions; 6 patients have LN regions, nodal status of the other 3 not given', use='None'),
    dict(accession='GSE299988', source='GEO', title='PTC with LN metastasis and radioiodine refractoriness (array)', data_type='Bulk mRNA array, surgical tissue',
         decision=NA, criterion='', note='10 tumours, 4 normal', use='None'),
    dict(accession='GSE129562', source='GEO', title='Lateral neck node metastasis of papillary microcarcinoma (Illumina array)', data_type='Bulk mRNA array, surgical tissue',
         decision=NA, criterion='', note='8 PTC (3 N0, 5 N1b) + 8 normal', use='None'),
]

H = pd.read_csv(RAW, sep='\t')
H = H.groupby('accession').agg(query=('query', lambda s: ' + '.join(sorted(set(s)))), title=('title', 'first'),
                               n_samples=('n_samples', 'first'), type=('type', 'first'), date=('date', 'first')).reset_index()
rows = []
for _, r in H.iterrows():
    dec, crit, note, use = D.get(r.accession, (EXC, NT[0], 'Not thyroid tissue', 'None'))
    rows.append(dict(accession=r.accession, source=f'GEO query: {r.query}', title=r.title, data_type=r.type,
                     geo_samples=r.n_samples, release_date=r.date, decision=dec, criterion=crit, note=note, use=use))
rows += [dict(o, geo_samples=None, release_date=None) for o in OTHER]
S = pd.DataFrame(rows)
order = {INC: 0, EXT: 1, NOTINC: 2, NA: 3, EXC: 4}
S = S.sort_values(['decision', 'criterion', 'accession'], key=lambda c: c.map(order) if c.name == 'decision' else c).reset_index(drop=True)
missing = set(D) - set(H.accession)
assert not missing, missing
S.to_csv(f'{OUT}/table_dataset_screening.tsv', sep='\t', index=False)
CRIT = pd.DataFrame([('A1', 'Human postnatal thyroid tissue (tumour, metastasis, paratumour, benign, normal)'),
                     ('A2', 'Single-cell or single-nucleus RNA-seq with deposited counts'),
                     ('A3', 'Follicular-cell-derived thyroid disease or normal thyroid'),
                     ('A4', 'Primary tissue: no cell lines, organoids, iPSC derivatives or xenografts'),
                     ('A5', 'Not restricted to one sorted immune subset'),
                     ('A6', 'Adequate depth: most barcodes >= 200 genes and >= 500 UMI'),
                     ('F1', 'FNA arm: human thyroid fine-needle aspirate'),
                     ('F2', 'FNA arm: genome-wide mRNA measured (not miRNA, methylation or a masked gene panel)')],
                    columns=['criterion', 'definition'])
CRIT.to_csv(f'{OUT}/table_eligibility_criteria.tsv', sep='\t', index=False)
LOG = pd.DataFrame([dict(source='GEO DataSets (E-utilities)', query_name=k, query=v, run_date='2026-12-10',
                         hits=int((pd.read_csv(RAW, sep='\t')['query'] == k).sum())) for k, v in Q.items()])
LOG.to_csv(f'{OUT}/table_search_log.tsv', sep='\t', index=False)
print(S.decision.value_counts().to_string()); print(S[S.decision != EXC][['accession', 'decision', 'use']].to_string(index=False))
