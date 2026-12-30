"""Malignant thyrocyte calling with inferred copy-number variation plus an expression index.

CNV       infercnvpy (Python port of inferCNV; Tirosh et al. 2016 / Patel et al. 2014), run PER PATIENT on thyrocytes
          against that patient's own T/NK, myeloid, endothelial and fibroblast cells (no cross-batch reference).
          Gene order: Ensembl GRCh38 release 110 GTF. Window 250 genes.
          Per cell: CNV score = mean |inferred CNV|; CNV correlation = Pearson r with the patient's tumour CNV
          profile (mean of the top-10%-scoring thyrocytes from tumour/LN samples).
          CNV-positive = score > 99th percentile of the patient's reference cells AND correlation > 0.3.
Expr.     PTC-vs-differentiation index (as v1) with a DATASET-specific threshold: 95th percentile of
          paratumour/normal thyrocytes of the same dataset (or of all datasets if none).
Final     malignant = thyrocyte in a tumour or metastasis sample AND (in a metastasis OR CNV-positive OR expression-high).
          Paratumour/normal thyrocytes are never malignant; their CNV/expression positivity rate is the false-positive rate.
          'call_basis' records which evidence supported each call, so analyses can be repeated on CNV-supported cells only.
ATC       In anaplastic samples, fibroblast/pericyte/unresolved cells are also CNV-queried (fibroblasts leave the reference);
          they are called malignant only if their CNV profile matches the patient's epithelial tumour clone
          (correlation > 99th percentile of reference cells, min 0.3) and that clone has >= 20 CNV-positive tumour thyrocytes.
Contam.   Paratumour samples (>= 20 thyrocytes) with > 20% CNV-positive thyrocytes (and > 5x the reference rate) are flagged
          'para_contaminated' and excluded from thresholds, false-positive rates and tumour-vs-normal comparisons.
"""
import os, warnings
import numpy as np, pandas as pd, scanpy as sc, infercnvpy as cnv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
VER = os.environ.get('ATLAS_VER', 'v3')     # v2 = original 4 datasets; v3 = expanded atlas
ANN = 'sample_annotation.tsv' if VER == 'v2' else 'sample_annotation_v3.tsv'
V2, OUT = f'{ROOT}/data/processed/{VER}', f'{ROOT}/results/{VER}_malignant'
os.makedirs(OUT, exist_ok=True)
GTF = f'{ROOT}/data/raw/annotations/gencode_v44/Homo_sapiens.GRCh38.110.gtf.gz'

def main():
    A = sc.read_h5ad(f'{V2}/scrna_atlas_v2.h5ad')
    # restore the step-2 compartments (this step overwrites them, so re-runs must start from the step-2 labels)
    ann = pd.read_csv(f'{ROOT}/results/{VER}_atlas/table_cluster_annotation.tsv', sep='\t', index_col=0)
    cl = A.obs['leiden_2.0'].astype(int)
    A.obs['compartment'] = cl.map(ann.compartment).astype(str).values
    A.obs['compartment_flag'] = cl.map(ann.flag.fillna('')).astype(str).values
    mixed = A.obs.compartment_flag == 'mixed/low-confidence'
    A.obs.loc[mixed, 'compartment'] = A.obs.loc[mixed, 'marker_label_cell'].astype(str).replace({'ambiguous': 'Unresolved'}).values
    A.obs.loc[mixed & (A.obs.compartment != 'Unresolved'), 'compartment_flag'] = 'cell-level label (mixed cluster)'
    A.obs.loc[A.obs.compartment == 'Unresolved', 'compartment_flag'] = 'mixed/low-confidence'
    # low-quality clusters/cells (ambient-dominated, low-complexity droplets that passed the per-sample floor):
    # cluster median DecontX contamination > 0.2 AND median genes < 0.5 x atlas median; or cell contamination > 0.5
    A.obs['compartment'] = A.obs.compartment.astype(str); A.obs['compartment_flag'] = A.obs.compartment_flag.astype(str)
    cs = A.obs.groupby('leiden_2.0', observed=True)[['decontX_contamination', 'n_genes']].median()
    lq_cl = cs.index[(cs.decontX_contamination > 0.2) & (cs.n_genes < 0.5 * A.obs.n_genes.median())]
    lq = A.obs['leiden_2.0'].isin(lq_cl) | (A.obs.decontX_contamination > 0.5)
    print('low-quality clusters', list(lq_cl), 'cells flagged', int(lq.sum()), A.obs.loc[lq, 'compartment'].value_counts().to_dict())
    A.obs.loc[lq, 'compartment'] = 'Low-quality'; A.obs.loc[lq, 'compartment_flag'] = 'mixed/low-confidence'
    pd.Series({'low_quality_clusters': ','.join(map(str, lq_cl)), 'cells': int(lq.sum())}).to_csv(f'{OUT}/low_quality_flag.tsv', sep='\t')
    # gene positions from the Ensembl GTF (gene records; first occurrence of each gene_name; autosomes only)
    import gzip, re
    pos = {}
    with gzip.open(GTF, 'rt') as fh:
        for line in fh:
            if line.startswith('#'): continue
            f = line.split('\t', 9)
            if f[2] != 'gene': continue
            m = re.search(r'gene_name "([^"]+)"', f[8])
            if m and m.group(1) not in pos: pos[m.group(1)] = ('chr' + f[0], int(f[3]), int(f[4]))
    G = pd.DataFrame.from_dict(pos, orient='index', columns=['chromosome', 'start', 'end']).reindex(A.var_names)
    A.var['chromosome'], A.var['start'], A.var['end'] = G.chromosome.values, G.start.values, G.end.values
    A.var.loc[~A.var.chromosome.isin([f'chr{i}' for i in range(1, 23)]), 'chromosome'] = np.nan   # autosomes only
    print('genes with autosomal position', A.var.chromosome.notna().sum(), '/', A.n_vars)
    REF = ['T/NK', 'Myeloid', 'Endothelial', 'Fibroblast']
    TUM = ['primary', 'LN_met', 'LN_met_recurrent', 'distant_met']
    # REUSE_CNV=1: keep the per-cell CNV results already stored by a previous run of this (same) step and only
    # re-apply the calling rules (used when only the rules changed, not the inferCNV run itself)
    REUSE = os.environ.get('REUSE_CNV') == '1' and 'cnv_corr_thr' in A.obs
    if not REUSE:
        A.obs['cnv_score'] = np.nan; A.obs['cnv_corr'] = np.nan; A.obs['cnv_ref_p99'] = np.nan
        A.obs['cnv_corr_thr'] = np.nan; A.obs['epi_clone_ok'] = False
    rng = np.random.default_rng(3)
    prows, para_rows = [], []
    # anaplastic (ATC) tumour cells often lose thyroid identity and are annotated as fibroblast/pericyte-like:
    # in ATC samples those cells are CNV-queried too, and fibroblasts are removed from that patient's reference
    MES = ['Fibroblast', 'Pericyte/SMC', 'Unresolved']
    atc_s = A.obs.condition.astype(str).eq('ATC').values if 'condition' in A.obs else np.zeros(A.n_obs, bool)
    for p in ([] if REUSE else A.obs.patient.unique()):
        pm = (A.obs.patient == p).values
        is_atc = bool(atc_s[pm].any())
        thy = pm & ((A.obs.compartment == 'Thyrocyte').values | (atc_s & A.obs.compartment.isin(MES).values))
        ref_cats = [c for c in REF if not (is_atc and c == 'Fibroblast')]
        ref_all = np.where(pm & A.obs.compartment.isin(ref_cats).values & ~thy)[0]
        if thy.sum() < 50 or len(ref_all) < 100:
            prows.append(dict(patient=p, n_thyrocytes=int(thy.sum()), n_ref=len(ref_all), note='skipped: too few cells')); continue
        ref = rng.choice(ref_all, min(len(ref_all), 3000), replace=False)
        idx = np.sort(np.concatenate([np.where(thy)[0], ref]))
        P = A[idx].copy()
        P.obs['cnv_ref'] = np.where(np.isin(idx, ref_all), 'reference', 'query')
        cnv.tl.infercnv(P, reference_key='cnv_ref', reference_cat=['reference'], window_size=250, n_jobs=8)
        X = P.obsm['X_cnv']; X = X.toarray() if hasattr(X, 'toarray') else X
        score = np.abs(X).mean(1)
        q = (P.obs.cnv_ref == 'query').values; r = ~q
        tumq = q & P.obs.tissue.isin(TUM).values
        # tumour CNV profile from EPITHELIAL (thyrocyte-annotated) tumour cells only, so that mesenchymal-looking
        # cells in ATC are judged against the patient's unambiguous tumour clone, not against themselves
        epi = (P.obs.compartment == 'Thyrocyte').values
        base = tumq & epi if (tumq & epi).sum() >= 20 else (q & epi if (q & epi).sum() >= 20 else q)
        top = base & (score >= np.quantile(score[base], 0.9))
        prof = X[top].mean(0)
        corr = np.array([np.corrcoef(x, prof)[0, 1] for x in X])
        thr = np.quantile(score[r], 0.99)
        corr_thr = max(0.3, float(np.quantile(corr[r], 0.99)))        # reference cells give the null correlation
        A.obs.loc[P.obs_names[q], 'cnv_score'] = score[q]; A.obs.loc[P.obs_names[q], 'cnv_corr'] = corr[q]
        A.obs.loc[P.obs_names[q], 'cnv_ref_p99'] = thr; A.obs.loc[P.obs_names[q], 'cnv_corr_thr'] = corr_thr
        # an epithelial clone is only usable for ATC matching if it is itself clearly CNV-altered
        clone_ok = (prof.std() > 0) and (((score > thr) & epi & tumq).sum() >= 20)
        A.obs.loc[P.obs_names[q], 'epi_clone_ok'] = clone_ok
        pos = (score > thr) & (corr > 0.3)
        para = q & P.obs.tissue.isin(['paratumor', 'normal']).values
        mesq = q & ~epi
        if is_atc and mesq.any():
            prows_atc = dict(n_mes_queried=int(mesq.sum()), epi_clone_ok=clone_ok, corr_thr=round(corr_thr, 3),
                             mes_pos_old_rule=int((mesq & pos).sum()),
                             mes_pos_clone_matched=int((mesq & (score > thr) & (corr > corr_thr)).sum()) if clone_ok else 0)
        else:
            prows_atc = {}
        prows.append(dict(patient=p, dataset=P.obs.dataset.iloc[0], n_thyrocytes=int(q.sum()), n_ref=int(r.sum()),
                          cnv_pos_tumour=round(pos[tumq].mean(), 3) if tumq.any() else np.nan,
                          cnv_pos_paratumour=round(pos[para].mean(), 3) if para.any() else np.nan,
                          cnv_pos_reference=round(pos[r].mean(), 3), **prows_atc))
        for smp in P.obs.loc[para, 'sample'].unique():                 # per-sample paratumour CNV rate
            sm = para & (P.obs['sample'] == smp).values
            para_rows.append(dict(patient=p, sample=smp, n=int(sm.sum()), cnv_pos=round(pos[sm].mean(), 3),
                                  ref_rate=round(pos[r].mean(), 3)))
        # per-patient CNV heatmap (chromosome-ordered), tumour vs paratumour thyrocytes vs reference
        try:
            P.obs['grp'] = np.where(r, 'reference', np.where(P.obs.tissue.isin(TUM), 'tumour/LN thyrocytes', 'paratumour thyrocytes'))
            cnv.pl.chromosome_heatmap(P, groupby='grp', show=False, figsize=(12, 4))
            plt.savefig(f'{OUT}/cnv_heatmap_{p}.png', dpi=110, bbox_inches='tight'); plt.close('all')
        except Exception as e:
            print('heatmap failed', p, e)
        print(prows[-1], flush=True)
        del P
    if REUSE:
        print('REUSE_CNV: per-cell CNV results taken from the previous run')
        para_rows = pd.read_csv(f'{OUT}/table_paratumour_contamination.tsv', sep='\t').drop(columns='tumour_contaminated').to_dict('records')
    else:
        PR = pd.DataFrame(prows); PR.to_csv(f'{OUT}/table_cnv_per_patient.tsv', sep='\t', index=False)
    # paratumour samples whose thyrocytes carry the tumour CNV clone are likely tumour-contaminated:
    # flagged (> 20% CNV-positive and > 5x the reference rate) and excluded from every normal/paratumour comparison
    PS = pd.DataFrame(para_rows)
    if len(PS):
        PS['tumour_contaminated'] = (PS.n >= 20) & (PS.cnv_pos > 0.2) & (PS.cnv_pos > 5 * PS.ref_rate.clip(lower=0.002))
        PS.to_csv(f'{OUT}/table_paratumour_contamination.tsv', sep='\t', index=False)
        print('paratumour samples flagged as tumour-contaminated\n', PS[PS.tumour_contaminated].to_string(index=False))
        bad_s = set(PS.loc[PS.tumour_contaminated, 'sample'])
    else:
        bad_s = set()
    A.obs['para_contaminated'] = A.obs['sample'].astype(str).isin(bad_s) & A.obs.tissue.isin(['paratumor', 'normal'])

    # expression index, dataset-specific threshold
    ptc = ['KRT19', 'LGALS3', 'FN1', 'S100A4', 'MET', 'CITED1', 'TIMP1', 'SERPINA1', 'QPCT', 'PROS1', 'LRP4', 'TACSTD2', 'CLDN1', 'SLC34A2', 'FAM20C']
    tds = ['TG', 'TPO', 'DIO1', 'DIO2', 'TSHR', 'SLC26A4', 'SLC5A5', 'SLC5A8', 'PAX8', 'FOXE1', 'NKX2-1', 'GLIS3', 'DUOX1', 'DUOX2', 'TFF3', 'IYD']
    sc.tl.score_genes(A, [g for g in ptc if g in A.var_names], score_name='PTC_score', random_state=0)
    sc.tl.score_genes(A, [g for g in tds if g in A.var_names], score_name='TDS_score', random_state=0)
    A.obs['malig_index'] = A.obs.PTC_score - A.obs.TDS_score
    thy = A.obs.compartment == 'Thyrocyte'
    para = thy & A.obs.tissue.isin(['paratumor', 'normal']) & ~A.obs.para_contaminated
    atc_mes = pd.Series(atc_s, index=A.obs_names) & A.obs.compartment.isin(MES)
    glob_thr = A.obs.loc[para, 'malig_index'].quantile(0.95)
    A.obs['expr_thr'] = A.obs.dataset.map({d: (A.obs.loc[para & (A.obs.dataset == d), 'malig_index'].quantile(0.95)
                                                if (para & (A.obs.dataset == d)).sum() >= 200 else glob_thr) for d in A.obs.dataset.unique()}).astype(float)
    expr_hi = A.obs.malig_index > A.obs.expr_thr
    cnv_pos = (A.obs.cnv_score > A.obs.cnv_ref_p99) & (A.obs.cnv_corr > 0.3)
    in_tum = A.obs.tissue.isin(TUM); is_met = A.obs.tissue.str.contains('met')
    A.obs['cnv_pos'] = thy & cnv_pos.fillna(False)
    A.obs['expr_high'] = thy & expr_hi
    # is_met calls a thyrocyte in a metastasis malignant on sample site alone, with no molecular support;
    # atlas-wide it is the sole basis for 2,959 of the 84,310 malignant calls. GSE313389 contributes none of
    # those. When patient P1's tissue labels were corrected on 29 December 2026 (G313389_1A is the node and 1B
    # the tumour, per GEO's own sample titles), three thyrocytes in 1A that fail BOTH molecular criteria came
    # under this rule for the first time: malignancy index -0.61, -0.59 and -1.01 against a threshold of -0.56,
    # CNV score 0.009-0.014 against a reference 99th percentile of 0.016, and thyroid differentiation scores of
    # 0.39-0.87. The published object keeps them as non-malignant thyrocytes. That is a deliberate deviation
    # from the line below, on the ground that three cells with no CNV and a differentiated profile are better
    # read as benign thyroid inclusions in a node than as metastasis, and that re-deriving the atlas to move
    # three of 610,716 cells would change every downstream number for no gain. A rerun from this script WILL
    # call them malignant; nothing else about P1 differs.
    A.obs['malignant'] = thy & in_tum & (is_met | A.obs.cnv_pos | A.obs.expr_high)
    # dedifferentiated ATC cells: mesenchymal-looking cells whose CNV profile matches the patient's EPITHELIAL tumour
    # clone (correlation above the reference-cell 99th percentile) - normal stroma with noisy CNV signal is not called
    clone_match = (A.obs.cnv_score > A.obs.cnv_ref_p99) & (A.obs.cnv_corr > A.obs.cnv_corr_thr) & A.obs.epi_clone_ok.astype(str).eq('True')
    atc_cnv = atc_mes & in_tum & clone_match.fillna(False)
    A.obs.loc[atc_cnv, 'malignant'] = True; A.obs.loc[atc_cnv, 'cnv_pos'] = True
    print('ATC dedifferentiated (mesenchymal-annotated, CNV-positive) cells called malignant:', int(atc_cnv.sum()))
    basis = np.select([~A.obs.malignant, A.obs.cnv_pos & A.obs.expr_high, A.obs.cnv_pos, A.obs.expr_high, is_met],
                      ['not malignant', 'CNV + expression', 'CNV only', 'expression only', 'metastasis site only'], 'other')
    A.obs['call_basis'] = pd.Categorical(np.where(atc_cnv, 'CNV (ATC, dedifferentiated)', np.where(thy, basis, 'not thyrocyte')))
    A.obs['cell_state_l1'] = A.obs.compartment.astype(str)
    A.obs.loc[thy & ~A.obs.malignant, 'cell_state_l1'] = 'Thyrocyte (non-malignant)'
    A.obs.loc[A.obs.malignant, 'cell_state_l1'] = 'Thyrocyte (malignant)'
    A.obs.loc[atc_cnv, 'compartment'] = 'Thyrocyte'           # tumour cells of thyroid origin, whatever they now resemble

    thy_all = thy | atc_cnv                                   # include ATC cells moved into the thyrocyte compartment
    S = pd.crosstab([A.obs.loc[thy_all, 'dataset'], A.obs.loc[thy_all, 'tissue']], A.obs.loc[thy_all, 'call_basis'])
    S.to_csv(f'{OUT}/table_call_basis_by_tissue.tsv', sep='\t'); print(S)
    fp = pd.DataFrame({'CNV-positive': A.obs.loc[para, 'cnv_pos'].groupby(A.obs.loc[para, 'dataset']).mean(),
                       'expression-high': A.obs.loc[para, 'expr_high'].groupby(A.obs.loc[para, 'dataset']).mean()})
    fp.to_csv(f'{OUT}/table_false_positive_rate_paratumour.tsv', sep='\t'); print('false-positive rates in paratumour/normal thyrocytes\n', fp.round(3))
    met = thy & is_met
    sens = pd.DataFrame({'CNV-positive': A.obs.loc[met, 'cnv_pos'].groupby(A.obs.loc[met, 'patient']).mean(),
                         'expression-high': A.obs.loc[met, 'expr_high'].groupby(A.obs.loc[met, 'patient']).mean()})
    sens.to_csv(f'{OUT}/table_sensitivity_metastatic_thyrocytes.tsv', sep='\t'); print('sensitivity in metastatic thyrocytes\n', sens.round(3))
    tp = thy & A.obs.tissue.eq('primary')
    agree = pd.crosstab(A.obs.loc[tp, 'cnv_pos'], A.obs.loc[tp, 'expr_high'])
    agree.to_csv(f'{OUT}/table_cnv_vs_expression_primary.tsv', sep='\t'); print('primary-tumour thyrocytes: CNV vs expression\n', agree)
    A.write_h5ad(f'{V2}/scrna_atlas_v2.h5ad', compression='gzip')


if __name__ == '__main__':
    main()
