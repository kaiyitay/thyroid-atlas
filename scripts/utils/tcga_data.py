"""Shared TCGA loader: one definition of the TCGA analysis population, covariates, endpoints and
signatures.

Every bulk-association script imports this, so that the base and subtype-adjusted models are fitted
on identical patients and the same multiple-testing family.

Nodal endpoint definitions. In the cBioPortal THCA clinical file:
  AJCC_NODES_PATHOLOGIC_PN        N0 231 / N1 58 / N1a 93 / N1b 75 / NX 50 / missing 1
  LYMPH_NODES_EXAMINED            YES 390 / NO 107 / missing 11   (were any nodes examined)
  LYMPH_NODE_EXAMINED_COUNT       number examined; never 0 when recorded, NaN otherwise
  LYMPH_NODES_EXAMINED_HE_COUNT   number POSITIVE by H&E (N0 median 0, N1a median 3, N1b median 9)
Of the 231 patients staged N0, 54 are documented as having had no nodes examined and 8 have the
field unrecorded (62 in total); 169 have a documented examination. Clinical (cN) staging is not
distributed in this file, so every analysis uses pathological N.

  N1          original definition: any pN1* vs pN0, regardless of whether nodes were examined
  N1_strict   primary definition:  any pN1* vs pN0 with a documented nodal examination
  N1_ge3 / N1_ge6       as N1_strict but requiring >= 3 / >= 6 examined nodes in the N0 arm
  N1a_only / N1b_only   pN1a (or pN1b) vs the strict N0 arm
Cached derived matrices live in data/processed/v4_cache/.
"""
import os, json, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW = f'{ROOT}/data/raw'
INP = f'{ROOT}/results/v3_fna/inputs'
CACHE = f'{ROOT}/data/processed/v4_cache'
os.makedirs(CACHE, exist_ok=True)

SEED = 0
TDS_GENES = ['DIO1', 'DIO2', 'DUOX1', 'DUOX2', 'FOXE1', 'GLIS3', 'NKX2-1', 'PAX8', 'SLC26A4',
             'SLC5A5', 'SLC5A8', 'TG', 'TPO', 'TSHR', 'THRA', 'THRB']


# ---------------------------------------------------------------- expression + clinical
def load_tcga():
    """log2(TPM+1) protein-coding primary-tumour matrix (patients x genes) and the clinical table."""
    cache = f'{CACHE}/tcga_expr.pkl'
    if os.path.exists(cache):
        Et, cl = pd.read_pickle(cache)
        return Et, cl
    tpm = pd.read_csv(f'{RAW}/TCGA_THCA/tcga_thca_tpm.tsv.gz', sep='\t', index_col=0)
    genes = pd.read_csv(f'{RAW}/TCGA_THCA/tcga_genes.tsv', sep='\t', index_col=0)
    tpm = tpm[genes.reindex(tpm.index).gene_type.values == 'protein_coding']
    tpm.index = genes.reindex(tpm.index).gene_name.values
    tpm = tpm.groupby(level=0).mean()
    samp = pd.read_csv(f'{RAW}/TCGA_THCA/tcga_samples.tsv', sep='\t')
    samp = samp[samp.sample_type == 'Primary Tumor'].drop_duplicates('patient')
    cl = pd.read_csv(f'{RAW}/TCGA_THCA/cbio_thca_tcga_patient.tsv', sep='\t', index_col=0)
    cl = cl.loc[cl.index.intersection(samp.patient)]
    Et = np.log2(tpm[samp.set_index('patient').loc[cl.index, 'sample']].T + 1)
    Et.index = cl.index
    Et = Et.loc[:, Et.mean() > 0.5]
    pd.to_pickle((Et, cl), cache)
    return Et, cl


def drivers(cl):
    """BRAF V600E and RAS-hotspot patient sets, plus kinase-fusion patients."""
    mut = pd.DataFrame(json.load(open(f'{RAW}/TCGA_THCA/cbio_driver_mutations.json')))
    braf = set(mut[(mut.entrezGeneId == 673) & (mut.proteinChange == 'V600E')].patientId)
    ras = set(mut[mut.entrezGeneId.isin([3265, 4893, 3845])
                  & mut.proteinChange.str.match(r'(G12|G13|Q61)')].patientId)
    fus = set()
    fp = f'{RAW}/TCGA_THCA_fusions/thca_pancan_structural_variants.json'
    if os.path.exists(fp):
        sv = pd.DataFrame(json.load(open(fp)))
        kin = {'RET', 'NTRK1', 'NTRK3', 'ALK', 'BRAF', 'FGFR2', 'MET', 'LTK', 'PPARG'}
        for c in ('site1HugoSymbol', 'site2HugoSymbol'):
            if c in sv.columns:
                fus |= set(sv[sv[c].isin(kin)].patientId)
    return braf, ras & set(cl.index) - braf, fus


def covariates(cl, braf):
    return pd.DataFrame({
        'purity': purity().reindex(cl.index),
        'age': cl.AGE.astype(float),
        'male': (cl.SEX == 'Male').astype(float),
        'BRAF': [1.0 if p in braf else 0.0 for p in cl.index],
        'nonclassical': (~cl.HISTOLOGICAL_DIAGNOSIS.fillna('').str.contains('Classical')).astype(float),
    }, index=cl.index)


def purity():
    pur = pd.read_csv(f'{RAW}/TCGA_PanCanAtlas/absolute_purity.txt', sep='\t')
    pur = pur[pur.array.str.endswith('-01')].assign(pid=lambda d: d.array.str[:12])
    return pur.drop_duplicates('pid').set_index('pid').purity


# ---------------------------------------------------------------- nodal endpoints
def nodal_endpoints(cl):
    """All nodal endpoint definitions, plus a per-patient table describing the N0 arm."""
    pn = cl.AJCC_NODES_PATHOLOGIC_PN.fillna('')
    examined = cl.LYMPH_NODES_EXAMINED.fillna('')
    n_ex = cl.LYMPH_NODE_EXAMINED_COUNT
    is_n1 = pn.str.match(r'N1')
    is_n0 = pn == 'N0'
    # a documented examination = the YES flag or a recorded count of >= 1
    documented = (examined == 'YES') | (n_ex >= 1)
    n0_class = pd.Series('not N0', index=cl.index, dtype=object)
    n0_class[is_n0 & documented] = 'N0, nodes examined'
    n0_class[is_n0 & ~documented & (examined == 'NO')] = 'N0, documented no nodes examined'
    n0_class[is_n0 & ~documented & (examined == '')] = 'N0, examination not recorded'

    def mk(n1_mask, n0_mask):
        y = pd.Series(np.nan, index=cl.index)
        y[n0_mask] = 0.0
        y[n1_mask] = 1.0
        return y

    n0_strict = is_n0 & documented
    eps = {
        'N1': mk(is_n1, is_n0),
        'N1_strict': mk(is_n1, n0_strict),
        'N1_ge3': mk(is_n1, is_n0 & (n_ex >= 3)),
        'N1_ge6': mk(is_n1, is_n0 & (n_ex >= 6)),
        'N1a_only': mk(pn == 'N1a', n0_strict),
        'N1b_only': mk(pn == 'N1b', n0_strict),
    }
    info = pd.DataFrame({'pN': pn, 'examined_flag': examined, 'n_examined': n_ex,
                         'n_positive_he': cl.LYMPH_NODES_EXAMINED_HE_COUNT, 'n0_class': n0_class})
    return eps, info


def ete_endpoints(cl):
    pT = cl.AJCC_TUMOR_PATHOLOGIC_PT.fillna('')
    return {'ETE': cl.EXTRATHYROIDAL_EXTENSION.notna().astype(float).where(pT != ''),
            'Gross ETE': pT.str.match(r'T4').astype(float).where(pT != '')}


# ---------------------------------------------------------------- signatures and scoring
def signature_sets():
    """name -> {signature: [genes]} for the frozen cell-level set and the patient-level pseudobulk set."""
    SS = json.load(open(f'{INP}/state_signatures.json'))
    NM = json.load(open(f'{INP}/state_names.json'))
    COMP = json.load(open(f'{INP}/state_compartment.json'))
    TR = json.load(open(f'{INP}/tracked_signatures.json'))
    cell = {NM.get(k, k): v for k, v in SS.items()}
    kind = {NM.get(k, k): 'state' for k in SS}
    cmp_ = {NM.get(k, k): COMP.get(k, '') for k in SS}
    sets = {'cell_v3c': cell}
    pb = f'{ROOT}/results/v3_states/pseudobulk_markers/state_signatures_pseudobulk.json'
    if os.path.exists(pb):
        P = json.load(open(pb))
        sets['pseudobulk'] = {NM.get(k, k): v for k, v in P.items()}
    tracked = dict(TR)
    for k in TR:
        kind[k] = 'cell-restricted pathway'
        cmp_[k] = k.split('-restricted')[0]
    return sets, tracked, kind, cmp_


def zscore(d):
    return (d - d.mean()) / d.std(ddof=0).replace(0, 1)


def score_signature(E, genes):
    gg = [g for g in genes if g in E.columns]
    if not gg:
        return pd.Series(np.nan, index=E.index), 0
    return zscore(E[gg]).mean(1), len(gg)


class FastScorer:
    """Pre-standardises a gene matrix once, so a signature score becomes a column mean.

    Numerically identical to score_signature - the same ddof=0 z-score over the same available genes -
    but the standardisation happens once instead of per signature, which is what makes thousands of null
    signature sets feasible. Use this wherever many signature sets are scored on one matrix, so that the
    null analyses and the observed values come from the same scoring path.
    """

    def __init__(self, E):
        self.index = E.index
        self.genes = list(E.columns)
        self.gix = {g: i for i, g in enumerate(self.genes)}
        self.Z = np.nan_to_num(((E - E.mean()) / E.std(ddof=0).replace(0, 1)).values)
        self.n_samples = self.Z.shape[0]

    def cols(self, genes):
        return [self.gix[g] for g in genes if g in self.gix]

    def score(self, cols):
        return self.Z[:, list(cols)].mean(1)

    def series(self, cols):
        return pd.Series(self.score(cols), index=self.index)

    def corr_with_gene(self, j):
        """Pearson correlation of every gene with gene j, from the standardised matrix."""
        s = np.sqrt((self.Z ** 2).sum(0) / self.n_samples)
        s[s == 0] = np.inf
        return (self.Z[:, j] @ self.Z) / self.n_samples / (s * s[j])

    def coherence(self, cols, rows=None):
        """Mean pairwise gene-gene correlation within a signature, optionally over a subset of samples
        (used when resampling, where the correlation must be recomputed on the resampled rows)."""
        cols = list(cols)
        if len(cols) < 3:
            return np.nan
        A = self.Z[:, cols] if rows is None else self.Z[np.asarray(rows)][:, cols]
        A = A - A.mean(0)
        sdv = A.std(0, ddof=0)
        sdv[sdv == 0] = np.inf
        A = A / sdv
        C = A.T @ A
        d = np.sqrt(np.diag(C))
        d[d == 0] = np.inf
        C = C / np.outer(d, d)
        return float(np.nanmean(C[np.triu_indices_from(C, 1)]))


def score_all(E, sigs):
    sc, ng = {}, {}
    for k, v in sigs.items():
        sc[k], ng[k] = score_signature(E, v)
    return pd.DataFrame(sc), ng


# ---------------------------------------------------------------- model helpers
def fit_logit(y, X):
    """Logistic fit on complete cases; returns (result, design) or (None, design)."""
    d = pd.concat([y.rename('y'), X], axis=1).dropna()
    if d.y.nunique() < 2 or len(d) < 20:
        return None, d
    try:
        return sm.Logit(d.y, sm.add_constant(d.drop(columns='y'))).fit(disp=0, maxiter=400), d
    except Exception:
        return None, d


def fdr(p):
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if ok.sum():
        out[ok] = multipletests(p[ok], method='fdr_bh')[1]
    return out


def vif(X):
    """Variance inflation factors for a design matrix (no constant)."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    Z = sm.add_constant(X.dropna())
    return pd.Series({c: variance_inflation_factor(Z.values, i)
                      for i, c in enumerate(Z.columns) if c != 'const'})


class TCGA:
    """Everything a v4 analysis needs, loaded once."""

    def __init__(self, signature_set='cell_v3c'):
        self.Et, self.cl = load_tcga()
        self.braf, self.ras, self.fusion = drivers(self.cl)
        self.COV = covariates(self.cl, self.braf)
        self.nodal, self.nodal_info = nodal_endpoints(self.cl)
        self.ete = ete_endpoints(self.cl)
        sets, tracked, kind, cmp_ = signature_sets()
        self.signature_set = signature_set
        self.sigs = dict(sets[signature_set])
        self.sigs.update(tracked)
        self.kind, self.cmp = kind, cmp_
        self.states = [k for k in self.sigs if kind.get(k) == 'state']
        self.S, self.n_genes = score_all(self.Et, self.sigs)
        self.TDS = score_signature(self.Et, TDS_GENES)[0]

    def population(self, endpoint, extra=None):
        """Patients with the endpoint, all covariates and any extra columns present."""
        y = self.nodal.get(endpoint, self.ete.get(endpoint))
        cols = [y.rename('y'), self.COV]
        if extra is not None:
            cols.append(extra)
        return pd.concat(cols, axis=1).dropna().index


if __name__ == '__main__':
    t = TCGA()
    print('patients with expression:', len(t.Et), 'genes:', t.Et.shape[1])
    print('signatures:', len(t.sigs), '| states:', len(t.states))
    print('\nnodal endpoint denominators:')
    for k, v in t.nodal.items():
        n = v.dropna()
        print(f'  {k:10s} n={len(n):4d}  N1={int(n.sum()):4d}  N0={int((n == 0).sum()):4d}  '
              f'complete cases={len(t.population(k)):4d}')
    print('\nN0 arm composition:')
    print(t.nodal_info.n0_class.value_counts().to_string())
