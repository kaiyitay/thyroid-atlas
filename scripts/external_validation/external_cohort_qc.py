"""External single-cell cohort, step a: load and QC the datasets found eligible by dataset_census.

These datasets are NOT re-integrated into the atlas, which would renumber the 103 cellular states;
they are an independent validation cohort, used to ask whether each atlas state reappears in data
that played no part in defining it.

Samples (thyroid only; downloaded from GEO 2026-12-13):
  GSE275233  normal thyroid, 7 donors aged 25-73 (10x)
  GSE148673  anaplastic thyroid cancer, 5 tumours (10x; submitter UMI tables). Five libraries were
             later found to duplicate five GSE193581 libraries already in the atlas and the dataset
             was excluded from the validation cohort; it is loaded here, where that screen runs.
  GSE266330  thyroid-cancer bone metastases, 2 patients (10x)
  GSE264080  thyroid carcinoma, 4 enzymatic-dissociation libraries; GSE263784 1 ACME library (same
             method study; patient identity not stated, treated as one source)
  GSE224719  anaplastic thyroid cancer, 1 patient, 4 pre-treatment libraries (post-treatment library
             not used)

QC: identical rules to cell_qc_filter (per sample 5-MAD UMI/genes, 3-MAD mitochondrial capped
10-25%, floor 200 genes / 500 UMI). Doublets and ambient RNA: doublets_and_ambient_rna.R with
ATLAS_VER=v3_external.
"""
import os, sys, glob
import numpy as np, pandas as pd, scanpy as sc, anndata as ad, scipy.sparse as sp, scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.cell_qc import MT13, mad_out
from utils.external_cohort import _mtx

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW, OUTD = f'{ROOT}/data/raw', f'{ROOT}/data/processed/v3_external/samples'
QC = f'{ROOT}/results/v3_external'
os.makedirs(OUTD, exist_ok=True); os.makedirs(QC, exist_ok=True)

S = []
for g, age, sex in zip(['GSM8473232_Y1', 'GSM8473233_Y2', 'GSM8473234_Y6', 'GSM8473235_Y8', 'GSM8473236_OT1', 'GSM8473237_OT2', 'GSM8473238_OT4'],
                       [25, 26, 30, 29, 73, 73, 70], ['M', 'F', 'F', 'M', 'F', 'M', 'M']):
    S.append(dict(dataset='GSE275233', sample=g.split('_')[1], patient=f"GSE275233_{g.split('_')[1]}", tissue='normal',
                  condition='Normal donor', reader='mtx', file=f'{RAW}/GSE275233/download/{g}', note=f'{age} y, {sex}'))
for i in range(1, 6):
    S.append(dict(dataset='GSE148673', sample=f'ATC{i}', patient=f'GSE148673_ATC{i}', tissue='primary', condition='ATC',
                  reader='copykat_txt', file=glob.glob(f'{RAW}/GSE148673/download/*_ATC{i}.txt.gz')[0], note=''))
for p in ('TC_01_1', 'TC_02_1'):
    S.append(dict(dataset='GSE266330', sample=p, patient=f'GSE266330_{p[:5]}', tissue='distant_met', condition='Thyroid cancer (histology not stated)',
                  reader='mtx', file=glob.glob(f'{RAW}/GSE266330/download/*_{p}_matrix.mtx.gz')[0].replace('_matrix.mtx.gz', ''), note='bone metastasis'))
for i in range(1, 5):
    f = glob.glob(f'{RAW}/GSE264080/download/*_enzymatic_{i}.mtx.gz')[0].replace('.mtx.gz', '')
    S.append(dict(dataset='GSE264080', sample=f'enzymatic_{i}', patient='GSE264080_GSE263784_source', tissue='primary',
                  condition='Thyroid carcinoma (histology not stated)', reader='mtx_alt', file=f, note='enzymatic dissociation'))
f = glob.glob(f'{RAW}/GSE263784/download/*_ACME_1.mtx.gz')[0].replace('.mtx.gz', '')
S.append(dict(dataset='GSE263784', sample='ACME_1', patient='GSE264080_GSE263784_source', tissue='primary',
              condition='Thyroid carcinoma (histology not stated)', reader='mtx_alt', file=f, note='ACME HS fixation'))
for i in range(1, 5):
    S.append(dict(dataset='GSE224719', sample=f'TXQ_{i}', patient='GSE224719_P1', tissue='primary', condition='ATC',
                  reader='seurat_export', file=f'{RAW}/GSE224719/converted', note='pre-treatment'))
ANN = pd.DataFrame(S)


def read_mtx(m, f, b):
    X = sc.read_mtx(m).X.T.tocsr()
    g = pd.read_csv(f, sep='\t', header=None); g = g[1] if g.shape[1] > 1 else g[0]
    return ad.AnnData(X=X, obs=pd.DataFrame(index=pd.read_csv(b, sep='\t', header=None)[0].values), var=pd.DataFrame(index=g.values))


_SEU = {}


def load(r):
    if r.reader == 'mtx':
        a = read_mtx(r.file + '_matrix.mtx.gz', r.file + '_features.tsv.gz', r.file + '_barcodes.tsv.gz')
    elif r.reader == 'mtx_alt':
        a = read_mtx(r.file + '.mtx.gz', r.file + '_features.tsv.gz', r.file + '_barcodes.tsv.gz')
    elif r.reader == 'copykat_txt':
        df = pd.read_csv(r.file, sep='\t', index_col=0, skiprows=[1, 2], header=0)   # rows 2-3 are CopyKAT calls
        a = ad.AnnData(X=sp.csr_matrix(df.values.T.astype(np.float32)), obs=pd.DataFrame(index=df.columns.astype(str)), var=pd.DataFrame(index=df.index.astype(str)))
    elif r.reader == 'seurat_export':
        if not _SEU:
            m = read_mtx(_mtx(f'{r.file}/matrix.mtx'), f'{r.file}/genes.tsv', f'{r.file}/barcodes.tsv')
            m.obs = pd.read_csv(f'{r.file}/meta.tsv', sep='\t', index_col=0).loc[m.obs_names]
            _SEU['a'] = m
        m = _SEU['a']; a = m[m.obs['orig.ident'] == r['sample']].copy(); a.obs = pd.DataFrame(index=a.obs_names)
    a.var_names_make_unique(); a.X = sp.csr_matrix(a.X, dtype=np.float32)
    return a


rows = []
for _, r in ANN.iterrows():
    a = load(r)
    tot = np.asarray(a.X.sum(1)).ravel(); ng = np.asarray((a.X > 0).sum(1)).ravel()
    pmt = np.asarray(a.X[:, a.var_names.isin(MT13)].sum(1)).ravel() / np.maximum(tot, 1) * 100
    o_umi, _ = mad_out(np.log1p(tot), 5); o_gen, _ = mad_out(np.log1p(ng), 5)
    _, mthi = mad_out(pmt, 3, 'upper'); mthr = float(np.clip(mthi, 10, 25)); o_mt = pmt > mthr
    floor = (ng < 200) | (tot < 500)
    keep = ~(o_umi | o_gen | o_mt | floor)
    rows.append(dict(dataset=r.dataset, sample=r['sample'], barcodes=a.n_obs, removed_UMI_outlier=int(o_umi.sum()),
                     removed_gene_outlier=int(o_gen.sum()), removed_mitochondrial=int(o_mt.sum()),
                     removed_below_200_genes_or_500_UMI=int(floor.sum()), cells_after_cell_QC=int(keep.sum()),
                     median_UMI=int(np.median(tot[keep])), median_genes=int(np.median(ng[keep]))))
    a = a[keep].copy(); a.obs_names = [f"{r.dataset}_{r['sample']}_{b}" for b in a.obs_names]
    d = f"{OUTD}/{r.dataset}_{r['sample']}"; os.makedirs(d, exist_ok=True)
    sio.mmwrite(f'{d}/matrix.mtx', a.X.T.tocsc().astype(np.float32), field='real')
    pd.Series(a.var_names).to_csv(f'{d}/genes.tsv', index=False, header=False)
    pd.Series(a.obs_names).to_csv(f'{d}/barcodes.tsv', index=False, header=False)
    print(rows[-1], flush=True)
ANN.drop(columns='file').to_csv(f'{QC}/external_sample_annotation.tsv', sep='\t', index=False)
pd.DataFrame(rows).to_csv(f'{QC}/table_external_qc.tsv', sep='\t', index=False)
