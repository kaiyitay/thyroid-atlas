"""Reading a sample's counts, and the median-absolute-deviation outlier rule.

Cell QC and the per-barcode attribution of removals both read the raw matrices the same way and
apply the same outlier rule, so the readers and the rule live here. ATLAS_VER selects the sample
sheet and the output directory, exactly as the QC step does.
"""
import glob, os

import numpy as np, pandas as pd, scanpy as sc, anndata as ad, scipy.sparse as sp

from utils.paths import ROOT

VER = os.environ.get('ATLAS_VER', 'v3')     # v2 = original 4 datasets; v3 = expanded atlas
ANN = 'sample_annotation.tsv' if VER == 'v2' else 'sample_annotation_v3.tsv'
RAW, PROC = f'{ROOT}/data/raw', f'{ROOT}/data/processed/{VER}'
QC_OUT = f'{ROOT}/results/{VER}_qc'

# the 13 protein-coding mitochondrial genes, identical for 10x and BD Rhapsody
MT13 = ['MT-ND1', 'MT-ND2', 'MT-CO1', 'MT-CO2', 'MT-ATP8', 'MT-ATP6', 'MT-CO3', 'MT-ND3', 'MT-ND4L', 'MT-ND4', 'MT-ND5', 'MT-ND6', 'MT-CYB']


def mtx_path(path):
    """Matrix files are stored gzipped to save space; fall back to a plain .mtx if present."""
    return path + '.gz' if os.path.exists(path + '.gz') else path


def sample_sheet():
    """The harmonised sample sheet for this ATLAS_VER."""
    return pd.read_csv(f'{RAW}/annotations/{ANN}', sep='\t')



_COMBINED = {}


def load_v3(r):
    f = r.file
    if r.reader == 'h5':
        a = sc.read_10x_h5(f)
    elif r.reader == 'mtx':
        feat = glob.glob(f + '_features.tsv.gz') + glob.glob(f + '_genes.tsv.gz')
        m = sc.read_mtx(f + '_matrix.mtx.gz').X.T.tocsr()
        g = pd.read_csv(feat[0], sep='\t', header=None)[1].values
        bc = pd.read_csv(f + '_barcodes.tsv.gz', sep='\t', header=None)[0].values
        a = ad.AnnData(X=m, obs=pd.DataFrame(index=bc), var=pd.DataFrame(index=g))
    elif r.reader in ('table_gxc', 'combined_gxc'):
        path, sub = (f.split('|') + [None])[:2]
        if path not in _COMBINED:
            df = pd.read_csv(path, sep='\t', index_col=0)
            df = df.loc[:, [c for c in df.columns if df[c].dtype != object]]       # drop a duplicated gene-name column
            _COMBINED.clear(); _COMBINED[path] = df
        df = _COMBINED[path]
        if sub: df = df.loc[:, df.columns.str.startswith(sub + '_')]
        a = ad.AnnData(X=sp.csr_matrix(df.values.T.astype(np.float32)), obs=pd.DataFrame(index=df.columns.astype(str)), var=pd.DataFrame(index=df.index.astype(str)))
    elif r.reader == 'bd_long':
        df = pd.read_csv(f, sep='\t', comment='#', usecols=['Cell_Index', 'Gene', 'RSEC_Adjusted_Molecules'])
        ci = pd.Categorical(df.Cell_Index.astype(str)); gi = pd.Categorical(df.Gene)
        m = sp.csr_matrix((df.RSEC_Adjusted_Molecules.values.astype(np.float32), (ci.codes, gi.codes)), shape=(len(ci.categories), len(gi.categories)))
        a = ad.AnnData(X=m, obs=pd.DataFrame(index=ci.categories.astype(str)), var=pd.DataFrame(index=gi.categories.astype(str)))
    a.var_names = a.var_names.str.replace(r'\.\d+$', '', regex=True) if a.var_names.str.startswith('ENSG').mean() > 0.5 else a.var_names
    return a


def load(r):
    if getattr(r, 'reader', 'v2') not in ('v2', '', None) and isinstance(r.reader, str):
        a = load_v3(r); a.var_names_make_unique(); a.X = sp.csr_matrix(a.X, dtype=np.float32); return a
    d = f'{RAW}/{r.dataset}/files'
    if r.dataset in ('GSE184362', 'GSE281736'):
        f = glob.glob(f'{d}/{r.gsm_file_prefix}_features.tsv.gz') + glob.glob(f'{d}/{r.gsm_file_prefix}_genes.tsv.gz')
        m = sc.read_mtx(f'{d}/{r.gsm_file_prefix}_matrix.mtx.gz').X.T.tocsr()
        g = pd.read_csv(f[0], sep='\t', header=None)[1].values
        bc = pd.read_csv(f'{d}/{r.gsm_file_prefix}_barcodes.tsv.gz', sep='\t', header=None)[0].values
        a = ad.AnnData(X=m, obs=pd.DataFrame(index=bc), var=pd.DataFrame(index=g))
    elif r.dataset == 'GSE191288':
        a = sc.read_10x_h5(f'{d}/{r.gsm_file_prefix}.h5')
    else:
        df = pd.read_csv(glob.glob(f'{d}/*_{r.gsm_file_prefix}_DBEC_MolsPerCell.csv.gz')[0], comment='#', index_col=0)
        a = ad.AnnData(X=sp.csr_matrix(df.values.astype(np.float32)), obs=pd.DataFrame(index=df.index.astype(str)), var=pd.DataFrame(index=df.columns))
    a.var_names_make_unique()
    a.X = sp.csr_matrix(a.X, dtype=np.float32)
    return a


def mad_out(x, n, side='both'):
    med = np.median(x); mad = np.median(np.abs(x - med)) * 1.4826
    lo, hi = med - n * mad, med + n * mad
    if side == 'upper': return x > hi, hi
    return (x < lo) | (x > hi), (lo, hi)

