"""The two bulk cohorts used throughout: TCGA-THCA and GSE60542.

The discovery association analysis, the aspirate retention analysis and the external replication
all need these two cohorts loaded the same way, so the loader lives here instead of being
re-executed out of another script's source text. The arithmetic is that of the original loader:
the same protein-coding filter, the same log2(TPM + 1) and log2 array scales, the same GSE60542
primary-tumour selection and the same clinical recoding.
"""
import os
from types import SimpleNamespace

import numpy as np, pandas as pd

from utils.paths import ROOT

RAW = f'{ROOT}/data/raw'
OUT = f'{ROOT}/results/v3_invasion/bulk_cohorts'

_CACHE = {}


def clinical_tcga(c):
    pt = c.AJCC_TUMOR_PATHOLOGIC_PT.fillna('')
    return pd.DataFrame({
        'age': c.AGE.astype(float),
        'male': (c.SEX == 'Male').astype(float),
        'histology_nonclassical': (~c.HISTOLOGICAL_DIAGNOSIS.fillna('').str.contains('Classical')).astype(float),
        'pT3_4': pt.str.match(r'T[34]').astype(float),
        'ETE': c.EXTRATHYROIDAL_EXTENSION.notna().astype(float),   # cBioPortal leaves 'None' blank
    }, index=c.index)


def read_series_matrix(path):
    import gzip
    meta, rows = {}, []
    with gzip.open(path, 'rt') as f:
        for line in f:
            if line.startswith('!Sample_'):
                k = line.split('\t')[0]
                v = [x.strip().strip('"') for x in line.rstrip('\n').split('\t')[1:]]
                meta.setdefault(k, []).append(v)
            elif line.startswith('"ID_REF"'):
                cols = [x.strip('"') for x in line.rstrip('\n').split('\t')]
                break
        df = pd.read_csv(f, sep='\t', header=None, comment='!', names=cols, index_col=0)
    ch = pd.DataFrame(index=meta['!Sample_geo_accession'][0])
    for v in meta['!Sample_characteristics_ch1']:
        key = v[0].split(': ')[0]
        ch[key] = [x.split(': ', 1)[1] if ': ' in x else np.nan for x in v]
    ch['title'] = meta['!Sample_title'][0]
    return df, ch


def load_bulk_cohorts(write_cohort_table=False, verbose=False):
    """TCGA-THCA and GSE60542, loaded once per process.

    write_cohort_table writes the GSE60542 primary-tumour table under results/; only the model
    script that owns that output asks for it, so importing the loader has no side effect on disk.
    """
    if 'cohorts' in _CACHE:
        return _CACHE['cohorts']

    # ---------------------------------------------------------------- TCGA-THCA
    tpm = pd.read_csv(f'{RAW}/TCGA_THCA/tcga_thca_tpm.tsv.gz', sep='\t', index_col=0)
    genes = pd.read_csv(f'{RAW}/TCGA_THCA/tcga_genes.tsv', sep='\t', index_col=0)
    tpm = tpm[genes.reindex(tpm.index).gene_type.values == 'protein_coding']
    tpm.index = genes.reindex(tpm.index).gene_name.values
    tpm = tpm.groupby(level=0).mean()
    samp = pd.read_csv(f'{RAW}/TCGA_THCA/tcga_samples.tsv', sep='\t')
    samp = samp[samp.sample_type == 'Primary Tumor'].drop_duplicates('patient')
    clin = pd.read_csv(f'{RAW}/TCGA_THCA/cbio_thca_tcga_patient.tsv', sep='\t', index_col=0)
    clin = clin.loc[clin.index.intersection(samp.patient)]
    expr_t = np.log2(tpm[samp.set_index('patient').loc[clin.index, 'sample']].T + 1)
    expr_t.index = clin.index
    y_t = clin.AJCC_NODES_PATHOLOGIC_PN.map(lambda s: 1 if str(s).startswith('N1') else (0 if s == 'N0' else np.nan))
    keep = y_t.notna() & clin.AJCC_TUMOR_PATHOLOGIC_PT.notna() & clin.AGE.notna()
    y_t, X_clin_t, expr_t = y_t[keep].astype(int), clinical_tcga(clin[keep]), expr_t[keep]

    # ---------------------------------------------------------------- GSE60542
    arr, ch = read_series_matrix(f'{RAW}/GSE60542/GSE60542_series_matrix.txt.gz')
    ann = pd.read_csv(f'{RAW}/GSE60542/GPL570.annot.gz', sep='\t', skiprows=27, usecols=['ID', 'Gene symbol']).dropna()
    ann = ann[~ann['Gene symbol'].str.contains('///')].set_index('ID')['Gene symbol']
    arr = arr.loc[arr.index.intersection(ann.index)]
    arr['sym'] = ann.reindex(arr.index).values
    arr = arr.assign(m=arr.drop(columns='sym').mean(1)).sort_values('m', ascending=False).drop_duplicates('sym').drop(columns='m').set_index('sym')
    if arr.max().max() > 100: arr = np.log2(arr.clip(lower=1))
    ch['ptype'] = ch.title.str.split(',').str[1].str.strip()
    ch['pid'] = ch.title.str.split(',').str[0].str.extract(r'^(\d+)')[0]
    prim = ch[(ch.ptype == 'Papillary thyroid carcinoma') & ~ch.title.str.split(',').str[0].str.contains(r'\d+[a-z]-')]
    prim = prim.drop_duplicates('pid')
    y_v = (prim['n0'] == 'N1').astype(int)
    pT = prim.tnm.str.extract(r'(?i)pT(\d)')[0].astype(float)
    X_clin_v = pd.DataFrame({'age': prim['age.at.operation'].astype(float), 'male': (prim.Sex == 'M').astype(float),
                             'histology_nonclassical': (prim['histological..subtype'] != 'Papillary').astype(float),
                             'pT3_4': (pT >= 3).astype(float),
                             'ETE': (prim['extrathyroidal.extension..where'] == 'yes').astype(float)}, index=prim.index)
    expr_v = arr[prim.index].T

    if verbose:
        print('TCGA:', y_t.value_counts().to_dict())
        print('GSE60542:', y_v.value_counts().to_dict())
    if write_cohort_table:
        os.makedirs(OUT, exist_ok=True)
        pd.concat([X_clin_v, y_v.rename('N1'), prim[['title', 'tnm', 'vascular.invasion']]], axis=1).to_csv(f'{OUT}/gse60542_primary_cohort.tsv', sep='\t')

    _CACHE['cohorts'] = SimpleNamespace(
        tpm=tpm, samp=samp, clin=clin, expr_t=expr_t, y_t=y_t, X_clin_t=X_clin_t,
        arr=arr, ch=ch, prim=prim, expr_v=expr_v, y_v=y_v, X_clin_v=X_clin_v)
    return _CACHE['cohorts']
