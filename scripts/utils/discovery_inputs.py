"""Inputs for the TCGA discovery association analysis, and the association fit itself.

The state and pathway signatures, the TCGA expression matrix, the covariates and the endpoints are
needed unchanged by the confounding models, the benchmark analyses, the BRAF-RAS reconstruction and
the marker-definition sensitivity analyses. They are built here once so that every one of those is
fitted on the same patients, with the same signatures and the same covariate definitions, instead
of re-executing the association script's source text.

Scoring is the same as the original: mean of the signature's genes after z-scoring each gene within
the cohort (ddof = 0), over the genes the cohort carries.
"""
import json
from types import SimpleNamespace

import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from utils.paths import ROOT
from utils.bulk_cohorts import load_bulk_cohorts

RAW, INP, OUT = f'{ROOT}/data/raw', f'{ROOT}/results/v3_fna/inputs', f'{ROOT}/results/v3_invasion'

_CACHE = {}


def zscore(d):
    """Gene-wise z-score within the cohort, as every signature score in the paper uses."""
    return (d - d.mean()) / d.std(ddof=0).replace(0, 1)


def score(E, genes):
    """Signature score and the number of its genes present in E."""
    gg = [g for g in genes if g in E.columns]
    return zscore(E[gg]).mean(1), len(gg)


def load_discovery_inputs(write_scores=False, verbose=False):
    """Signatures, TCGA expression, covariates, endpoints and signature scores.

    write_scores writes the TCGA signature-score matrix under results/; only the association script
    that owns that output asks for it.
    """
    if 'inputs' in _CACHE:
        return _CACHE['inputs']
    SS = json.load(open(f'{INP}/state_signatures.json'))
    NM = json.load(open(f'{INP}/state_names.json'))
    COMP = json.load(open(f'{INP}/state_compartment.json'))
    TR = json.load(open(f'{INP}/tracked_signatures.json'))
    SIG = {NM.get(k, k): v for k, v in SS.items()}
    SIG.update(TR)
    # tracked keys 'X-restricted: Name' are stored as 'Name [X]' in the retention table
    RNAME = {k: f"{k.split('-restricted: ')[1]} [{k.split('-restricted')[0]}]" for k in TR}
    # generic lineage markers (not state-derived) -> "is the state enriched beyond its compartment's amount?"
    LIN = {'Malignant thyrocyte': ['TG', 'TPO', 'PAX8', 'NKX2-1', 'KRT18', 'KRT8', 'EPCAM', 'CDH1'],
           'Fibroblast': ['COL1A1', 'COL1A2', 'COL3A1', 'DCN', 'LUM', 'PDGFRA'],
           'Pericyte/SMC': ['RGS5', 'ACTA2', 'MYH11', 'PDGFRB', 'NOTCH3'],
           'Myeloid': ['CD68', 'CD14', 'LYZ', 'CSF1R', 'AIF1', 'FCER1G'],
           'T/NK': ['CD3D', 'CD3E', 'CD2', 'NKG7', 'PTPRC'], 'B': ['MS4A1', 'CD79A', 'CD79B', 'CD19'],
           'Plasma': ['MZB1', 'JCHAIN', 'TNFRSF17', 'DERL3'], 'Endothelial': ['PECAM1', 'VWF', 'CDH5', 'CLDN5', 'EMCN'],
           'pDC': ['LILRA4', 'CLEC4C', 'IL3RA']}
    KIND = {**{NM.get(k, k): 'state' for k in SS}, **{k: 'cell-restricted pathway' for k in TR}}
    CMP = {**{NM.get(k, k): COMP.get(k, '') for k in SS}, **{k: k.split('-restricted')[0] for k in TR}}
    EPI = ['TG', 'TPO', 'PAX8', 'NKX2-1', 'KRT18', 'KRT8', 'EPCAM', 'CDH1']
    ret = pd.read_csv(f'{ROOT}/results/v3_fna/retention/table_signature_retention.tsv', sep='\t').set_index('signature')
    # ---------------------------------------------------------------- cohorts
    _C = load_bulk_cohorts()
    tpm, samp, ch60, prim60, arr60 = _C.tpm, _C.samp, _C.ch, _C.prim, _C.arr

    cl = pd.read_csv(f'{RAW}/TCGA_THCA/cbio_thca_tcga_patient.tsv', sep='\t', index_col=0)
    cl = cl.loc[cl.index.intersection(samp.patient)]
    Et = np.log2(tpm[samp.set_index('patient').loc[cl.index, 'sample']].T + 1); Et.index = cl.index
    Et = Et.loc[:, Et.mean() > 0.5]

    pur = pd.read_csv(f'{RAW}/TCGA_PanCanAtlas/absolute_purity.txt', sep='\t')
    pur = pur[pur.array.str.endswith('-01')].assign(pid=lambda d: d.array.str[:12]).drop_duplicates('pid').set_index('pid').purity
    mut = pd.DataFrame(json.load(open(f'{RAW}/TCGA_THCA/cbio_driver_mutations.json')))
    braf = set(mut[(mut.entrezGeneId == 673) & (mut.proteinChange == 'V600E')].patientId)
    ras = set(mut[mut.entrezGeneId.isin([3265, 4893, 3845]) & mut.proteinChange.str.match(r'(G12|G13|Q61)')].patientId)

    pT = cl.AJCC_TUMOR_PATHOLOGIC_PT.fillna('')
    COV = pd.DataFrame({'purity': pur.reindex(cl.index), 'age': cl.AGE.astype(float),
                        'male': (cl.SEX == 'Male').astype(float),
                        'BRAF': [1.0 if p in braf else 0.0 for p in cl.index],
                        'nonclassical': (~cl.HISTOLOGICAL_DIAGNOSIS.fillna('').str.contains('Classical')).astype(float)},
                       index=cl.index)
    ENDP_T = {
        'N1': cl.AJCC_NODES_PATHOLOGIC_PN.map(lambda s: 1.0 if str(s).startswith('N1') else (0.0 if s == 'N0' else np.nan)),
        'ETE': cl.EXTRATHYROIDAL_EXTENSION.notna().astype(float).where(pT != ''),
        'Gross ETE': pT.str.match(r'T4').astype(float).where(pT != ''),
    }
    print('TCGA n:', len(cl), {k: v.value_counts().to_dict() for k, v in ENDP_T.items()},
          'purity available', COV.purity.notna().sum(), 'BRAF', len(braf & set(cl.index)), 'RAS', len(ras & set(cl.index)))

    S_t = pd.DataFrame({k: score(Et, v)[0] for k, v in SIG.items()})
    NG_t = {k: score(Et, v)[1] for k, v in SIG.items()}
    LS_t = pd.DataFrame({c: score(Et, v)[0] for c, v in LIN.items()})
    def lin_of(k):
        c = CMP[k]
        return 'T/NK' if c == 'TNK' else c if c in LIN else None

    if verbose:
        print(len(SIG), 'signatures')
        print('TCGA n:', len(cl), {k: v.value_counts().to_dict() for k, v in ENDP_T.items()},
              'purity available', COV.purity.notna().sum(),
              'BRAF', len(braf & set(cl.index)), 'RAS', len(ras & set(cl.index)))
    if write_scores:
        S_t.to_csv(f'{OUT}/tcga_signature_scores.tsv.gz', sep='\t')
    _CACHE['inputs'] = SimpleNamespace(
        SIG=SIG, KIND=KIND, CMP=CMP, RNAME=RNAME, LIN=LIN, EPI=EPI, ret=ret,
        tpm=tpm, samp=samp, ch60=ch60, prim60=prim60, arr60=arr60,
        cl=cl, Et=Et, COV=COV, ENDP_T=ENDP_T, braf=braf, ras=ras,
        S_t=S_t, NG_t=NG_t, LS_t=LS_t, lin_of=lin_of,
        SS=SS, NM=NM, COMP=COMP, TR=TR, z=zscore, score=score, OUT=OUT)
    return _CACHE['inputs']


def tcga_state_associations(D):
    """The discovery association fit: one logistic model per signature per endpoint.

    D is the namespace from load_discovery_inputs. Unadjusted, covariate-adjusted and
    compartment-amount-adjusted odds ratios per SD of score, with BH FDR within each endpoint.
    """
    SIG, KIND, CMP, COV, ENDP_T = D.SIG, D.KIND, D.CMP, D.COV, D.ENDP_T
    S_t, NG_t, LS_t, lin_of = D.S_t, D.NG_t, D.LS_t, D.lin_of
    rows = []
    for ep, y in ENDP_T.items():
        for k in SIG:
            s = S_t[k]
            lc = lin_of(k)
            d = pd.concat([y.rename('y'), (s / s.std()).rename('score'), COV,
                           (LS_t[lc] if lc else pd.Series(0.0, index=s.index)).rename('lineage')], axis=1).dropna()
            a = roc_auc_score(d.y, d.score)
            r = dict(signature=k, kind=KIND[k], compartment=CMP[k], cohort='TCGA', endpoint=ep, n=len(d),
                     n_pos=int(d.y.sum()), n_genes=NG_t[k], AUROC=a)
            X0 = sm.add_constant(d[['score']]); X1 = sm.add_constant(d[['score'] + list(COV.columns)])
            X2 = sm.add_constant(d[['score'] + list(COV.columns) + (['lineage'] if lc else [])])
            for tag, X in (('unadj', X0), ('adj', X1), ('comp', X2)):
                try:
                    f = sm.Logit(d.y, X).fit(disp=0)
                    r[f'OR_{tag}'] = float(np.exp(f.params['score']))
                    r[f'lo_{tag}'], r[f'hi_{tag}'] = np.exp(f.conf_int().loc['score']).values
                    r[f'p_{tag}'] = float(f.pvalues['score'])
                except Exception:
                    r[f'OR_{tag}'] = r[f'p_{tag}'] = np.nan
            rows.append(r)
    T = pd.DataFrame(rows)
    for ep in ENDP_T:
        m = T.endpoint == ep
        for tag in ('unadj', 'adj', 'comp'):
            ok = m & T[f'p_{tag}'].notna()
            T.loc[ok, f'FDR_{tag}'] = multipletests(T.loc[ok, f'p_{tag}'], method='fdr_bh')[1]
    return T
