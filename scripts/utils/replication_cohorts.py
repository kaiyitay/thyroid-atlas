"""The cohorts of the external replication, and the frozen replication signature set.

The harmonised replication, its power simulation, the patient-level shift bootstrap and the
primary-endpoint rerun all evaluate the same signatures in the same four cohort configurations, so
the cohorts and the frozen set are built here once rather than re-executed out of the replication
script's source text.

The frozen set is preserved as it was defined: the signatures that reached FDR < 0.05 for nodal
metastasis in the original TCGA analysis, read from the existing replication table rather than
recomputed.
"""
import gzip
from types import SimpleNamespace

import numpy as np, pandas as pd

from utils.paths import ROOT, RAW
from utils.tcga_data import TCGA
from utils.bulk_cohorts import load_bulk_cohorts

_CACHE = {}


def load_gse60542():
    _C = load_bulk_cohorts()
    arr, prim = _C.arr, _C.prim
    E = arr[prim.index].T
    tnm = prim['tnm'].fillna('')
    mut = prim['mutational.status'].fillna('NA').astype(str)
    clin = pd.DataFrame({
        'age': pd.to_numeric(prim['age.at.operation'], errors='coerce'),
        'male': (prim['Sex'] == 'M').astype(float),
        'nonclassical': (~prim['histological..subtype'].fillna('').str.contains('Papillary')).astype(float),
        'pT3_4': tnm.str.contains(r'pT[34]').astype(float),
        'ETE': (prim['extrathyroidal.extension..where'].fillna('no') != 'no').astype(float),
        'size_cm': pd.to_numeric(prim['largest.dimension..primary.tumor..cm.'], errors='coerce'),
        'BRAF_mut': np.where(mut.str.contains('BRAF'), 1.0,
                             np.where(mut == 'NA', np.nan, 0.0)),
        'fusion': np.where(mut.str.contains('RET-PTC|NTRK|PAX8', regex=True), 1.0,
                           np.where(mut == 'NA', np.nan, 0.0)),
    }, index=prim.index)
    y = (prim['n0'] == 'N1').astype(float)
    return E, y, clin


def load_gse153659():
    L = [l.rstrip('\n').split('\t') for l in
         gzip.open(f'{RAW}/GSE153659/GSE153659_series_matrix.txt.gz', 'rt')
         if l.startswith('!Sample_title') or l.startswith('!Sample_characteristics')]
    meta = {'title': [x.strip('"') for x in L[0][1:]]}
    for l in L[1:]:
        v = [x.strip('"') for x in l[1:]]
        meta[v[0].split(':')[0]] = [x.split(': ', 1)[-1] for x in v]
    meta = pd.DataFrame(meta).set_index('title')
    fp = pd.read_excel(f'{RAW}/GSE153659/GSE153659_FPKM_Matrix.xlsx').set_index('gene_id')
    fp.columns = fp.columns.str.replace('FPKM.S_', '', regex=False)
    gmap = pd.read_csv(f'{RAW}/TCGA_THCA/tcga_genes.tsv', sep='\t')
    gmap = gmap.assign(e=gmap.gene_id.str.split('.').str[0]).drop_duplicates('e').set_index('e').gene_name
    fp = fp[fp.index.isin(gmap.index)]
    fp.index = gmap.loc[fp.index].values
    fp = fp.groupby(level=0).mean()
    tum = meta.index[meta['sample type'].str.contains('carcinoma', case=False, na=False)]
    E = np.log2(fp[tum].T + 1)
    m = meta.loc[tum]
    y = (~m['lymph node metastasis'].str.contains('none', case=False, na=False)).astype(float)
    clin = pd.DataFrame({'age': pd.to_numeric(m['age at diagnosis'], errors='coerce'),
                         'male': (m['gender'].str.lower() == 'male').astype(float),
                         'size_cm': pd.to_numeric(m['max tumor size (centimeter)'], errors='coerce')},
                        index=tum)
    return E, y, clin


def load_replication_cohorts(verbose=False):
    """The TCGA object, the frozen signature set, the two external cohorts and the cohort mapping."""
    if 'rep' in _CACHE:
        return _CACHE['rep']
    T = TCGA()

    # ------------------------------------------------------------ the frozen replication set
    REP = pd.read_csv(f'{ROOT}/results/v3_invasion/replication/table_replication_per_signature.tsv', sep='\t')
    FROZEN = REP.loc[REP['TCGA_FDR_N1'] < 0.05, 'signature'].tolist()
    FROZEN = [s for s in FROZEN if s in T.sigs]
    TCGA_DIR = REP.set_index('signature').TCGA_OR_N1.reindex(FROZEN).apply(
        lambda o: 1.0 if o > 1 else -1.0)

    # ------------------------------------------------------------ the external cohorts
    E60, y60, c60 = load_gse60542()
    E153, y153, c153 = load_gse153659()
    if verbose:
        print(f'frozen replication set: {len(FROZEN)} signatures '
              f'({sum(1 for s in FROZEN if T.kind.get(s) == "state")} states + '
              f'{sum(1 for s in FROZEN if T.kind.get(s) != "state")} cell-restricted pathways)')
        print(f'GSE60542  : {len(y60)} tumours, {int(y60.sum())} N1  | genes {E60.shape[1]}')
        print(f'GSE153659 : {len(y153)} tumours, {int(y153.sum())} N1 | genes {E153.shape[1]}')

    COHORTS = {
        'TCGA (N1, original)': (T.Et, T.nodal['N1'], T.COV.assign(
            pT3_4=T.cl.AJCC_TUMOR_PATHOLOGIC_PT.fillna('').str.match(r'T[34]').astype(float))),
        'TCGA (N1_strict)': (T.Et, T.nodal['N1_strict'], T.COV.assign(
            pT3_4=T.cl.AJCC_TUMOR_PATHOLOGIC_PT.fillna('').str.match(r'T[34]').astype(float))),
        'GSE60542': (E60, y60, c60),
        'GSE153659': (E153, y153, c153),
    }
    SHARED = ['age', 'male']           # the covariates all three cohorts carry
    _CACHE['rep'] = SimpleNamespace(T=T, REP=REP, FROZEN=FROZEN, TCGA_DIR=TCGA_DIR,
                                    COHORTS=COHORTS, SHARED=SHARED,
                                    E60=E60, y60=y60, c60=c60,
                                    E153=E153, y153=y153, c153=c153)
    return _CACHE['rep']
