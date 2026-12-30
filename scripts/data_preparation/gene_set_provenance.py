"""Provenance audit of every reference gene set used for bulk scoring.

`data/processed/gene_sets_used.json` holds 67 reference sets. No script in this repository wrote it,
so for each set there was no recorded answer to where the genes came from and whether they are the
published list. This script records that answer, set by set, after each was checked against its
source. It writes one table and changes no gene list.

Each set falls into one of three classes, stated explicitly in the table rather than implied:

  published    the genes are the published list, reproduced exactly (symbol updates aside)
  derived      genes taken from a named paper, but the paper defines no such gene set: the list was
               assembled from genes the paper mentions, sometimes across different analyses
  ad hoc       a canonical marker panel assembled for this study; no publication defines this list

Of the 18 sets audited, 6 are published lists, 2 are derived and 10 are ad hoc. The distinction
matters because the Methods described the curated sets as "curated published sets", which is true of
only a minority of them.

Verification was done on 2026-12-24 against the sources named in `source` below; quoted text in
`exact_source_gene_list` is from those sources.

Output: results/v5_provenance/table_gene_set_provenance.tsv
"""
import os, json, hashlib
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_provenance'; os.makedirs(OUT, exist_ok=True)
USED = f'{ROOT}/data/processed/gene_sets_used.json'
HALL = f'{ROOT}/data/raw/annotations/MSigDB_Hallmark_2020.json'

SCORE_BULK = ('mean of the genes after z-scoring each gene within the cohort; the score is then '
              'standardised within the analysis population')

# set -> (class, source, published list as the source gives it, n published, symbol changes, deviations)
P = {
 'Thyroid differentiation (TDS)': (
   'published',
   'TCGA Research Network, Cell 159:676-690 (2014), doi:10.1016/j.cell.2014.09.050; the 16 genes are '
   'defined in Supplementary Table S5F, nine of them named in the Figure 5 caption',
   'DIO1, DIO2, DUOX1, DUOX2, FOXE1, GLIS3, NKX2-1, PAX8, SLC26A4, SLC5A5, SLC5A8, TG, THRA, THRB, TPO, TSHR',
   16, 'none',
   'Membership is the published 16. The published TDS is the mean of log2 fold changes of these genes '
   'against normal thyroid; here the score is a within-cohort z-score mean, so values are not on the '
   'published scale and only the ranking of patients is comparable.'),

 'Partial EMT (Puram 2017)': (
   'published',
   'Puram et al., Cell 171:1611-1624.e24 (2017), doi:10.1016/j.cell.2017.10.044, Table S7, p-EMT column, '
   'top 30; rebuilt by puram_pemt_signature.py from the supplement PDF with its SHA-256 recorded',
   'SERPINE1, TGFBI, MMP10, LAMC2, P4HA2, PDPN, ITGA5, LAMA3, CDH13, TNC, MMP2, EMP3, INHBA, LAMB3, VIM, '
   'SEMA3C, PRKCDBP, ANXA5, DHRS7, ITGB1, ACTN1, CXCR7, ITGB6, IGFBP7, THBS1, PTHLH, TNFRSF6B, PDLIM7, CAV1, DKK3',
   30, 'PRKCDBP to CAVIN3, CXCR7 to ACKR3 (current HGNC symbols)',
   'None in membership. Table S7 prints 100 ranked genes per programme; the top 30 is the cut the authors '
   'state they used to score cells. In the single-cell atlas 27 of the 30 are measured (MMP10, CAVIN3 and '
   'TNFRSF6B are absent from the integrated feature space); all 30 are measured in TCGA.'),

 'T cell-inflamed GEP (Ayers 2017)': (
   'published',
   'Ayers et al., J Clin Invest 127:2930-2940 (2017), doi:10.1172/JCI91190, Figure 4 - the final 18-gene '
   'T cell-inflamed gene expression profile (GEP)',
   'TIGIT, CD27, CD8A, PDCD1LG2, LAG3, CD274, CXCR6, CMKLR1, NKG7, CCL5, PSMB10, IDO1, CXCL9, HLA-DQA1, '
   'CD276, STAT1, HLA-DRB1, HLA-E',
   18, 'none',
   'Membership is exact. The set was MISNAMED "IFN-gamma (Ayers 18)" until 25 Dec 2026 and is now named '
   'for what it is. In this paper the "IFN-gamma" signature is a different, '
   '6-gene set (IDO1, CXCL10, CXCL9, HLA-DRA, STAT1, IFNG) and the "expanded immune gene signature" is '
   'another 18-gene set (CD3D, IDO1, CIITA, CD3E, CCL5, GZMK, CD2, HLA-DRA, CXCL13, IL2RG, NKG7, HLA-E, '
   'CXCR6, LAG3, TAGAP, CXCL10, STAT1, GZMB), both in Table 2. What is used here is the T cell-inflamed '
   'GEP. The published GEP is a WEIGHTED score, "with weighting determined by the regression coefficients", '
   'on housekeeping-normalised NanoString data; here it is an unweighted mean of z-scores. The '
   'compartment-restricted implementation scored in the fine-grained analyses holds 6 of these 18 genes '
   '(CCL5, CD8A, CXCR6, LAG3, NKG7, TIGIT) and is named "T/NK-restricted: T cell-inflamed GEP '
   '(Ayers 2017) [6 of 18 genes]" so that it cannot be read as the published set.'),

 'TLS chemokines (12)': (
   'published',
   'Coppola et al., Am J Pathol 179:37-45 (2011), doi:10.1016/j.ajpath.2011.03.007 (origin); the 12 genes '
   'are listed verbatim in Messina et al., Sci Rep 2:765 (2012), doi:10.1038/srep00765',
   'CCL2, CCL3, CCL4, CCL5, CCL8, CCL18, CCL19, CCL21, CXCL9, CXCL10, CXCL11, CXCL13',
   12, 'none',
   'Membership is exact. The published score is the first principal component of the 12 genes, which the '
   'authors describe as approximating an average z-score; the unweighted mean of z-scores used here is '
   'close but not identical.'),

 'Thyroxine biosynthesis (Reactome)': (
   'published',
   'Reactome pathway R-HSA-209968 "Thyroxine biosynthesis", Homo sapiens, database version 99, '
   'fetched 2026-12-24 from the ContentService and cached under data/raw/reactome/; built by '
   'reactome_gene_sets.py as every distinct UniProt-backed gene name among the pathway participants',
   'CAV1, CGA, DIO1, DIO2, DIO3, DUOX1, DUOX2, DUOXA1, DUOXA2, IYD, SLC5A5, TPO, TSHB, TXNDC11',
   14, 'none',
   'None in membership: the set is the pathway as Reactome defines it. 13 of the 14 are measured in '
   'the single-cell atlas (TSHB, a pituitary subunit, is absent). It replaces a hand-written 10-gene '
   '"Iodide metabolism" list that lived inside malignant_state_characterisation.py and was never in '
   'gene_sets_used.json; that list is withdrawn. Six genes overlap the thyroid differentiation score, '
   'so the two columns of Fig. 2f are related but not independent.'),

 'Dedifferentiation-like (Pu 2021)': (
   'derived',
   'Pu et al., Nat Commun 12:6058 (2021), doi:10.1038/s41467-021-26343-3. The paper defines no '
   'dedifferentiation gene set; genes were taken from three separate statements in the text',
   'The paper names three dedifferentiation-related transcription factors: GATA2, MYC, SOX4. '
   '("State 3 thyrocytes had preferentially upregulated dedifferentiation-related TFs (GATA2, MYC, SOX4)")',
   3, 'none',
   'Only 3 of the 6 genes carry the dedifferentiation label in the source. S100A4 and HSPB1 are named by '
   'the paper as CELL-CYCLE genes upregulated in post-RAI subcutaneous metastases, a different comparison; '
   'TMSB4X is named as a gene upregulated in malignant vs non-malignant thyrocytes. The set is therefore a '
   'composite assembled here, not a signature reported by Pu et al., and should be cited as such.'
   ' Withdrawn: not scored in the malignant-state characterisation (Supplementary Table S7c), in the cell-restricted pathways or in the bulk reference sets. The panel that compared our states with the phenotypes Pu et al. describe (the former Supplementary Fig. 5c) was removed with it. The gene list is still published in Supplementary Table S8a.'),

 'Metallothioneins (LN, Pu 2021)': (
   'derived',
   'Pu et al., Nat Commun 12:6058 (2021), doi:10.1038/s41467-021-26343-3. The paper defines no '
   'metallothionein gene set; four genes are named in one sentence',
   'MT1X, MT2A, MT1E, MT1G ("nodal metastatic counterparts were characterized by upregulation of genes '
   '(MT1X, MT2A, MT1E, MT1G) in the metallothionein family")',
   4, 'none',
   'Two genes were added beyond the four the paper names: MT1F, which the paper mentions only in a separate '
   'list of genes correlated with the thyroid differentiation score, and MT1M, which does not appear in the '
   'paper at all. The set is a metallothionein-family panel, not a Pu et al. signature.'
   ' Withdrawn: not scored in the malignant-state characterisation (Supplementary Table S7c), in the cell-restricted pathways or in the bulk reference sets. The panel that compared our states with the phenotypes Pu et al. describe (the former Supplementary Fig. 5c) was removed with it. The gene list is still published in Supplementary Table S8a.'),
}

ADHOC = {
 'KRT19/FN1 invasive epithelium':
   'Canonical papillary-carcinoma epithelial and invasive markers. Named for the two genes that lead it. No '
   'publication defines this list. WITHDRAWN from the malignant-state characterisation for that reason: '
   'no published signature describes this combined epithelial-and-invasive construct, and the nearest '
   'published epithelial programmes (the Epi dif. meta-signatures of Puram et al., Table S7) are squamous '
   '- keratins KRT6/14/16, SPRR1B, kallikreins - and so are not applicable to thyroid follicular '
   'epithelium. It is no longer a column of Fig. 2f and no longer scored in Supplementary Table S7c, and '
   'the state annotations that once cited it now rest on marker expression and Gavish concordance. Also '
   'WITHDRAWN from the cell-restricted pathways of the nodal-association analysis, so it is no longer '
   'scored anywhere in the manuscript.',
 'T-cell exhaustion':
   'Canonical exhaustion checkpoints and markers (co-inhibitory receptors plus TOX, ENTPD1, LAYN, CXCL13). '
   'Consistent with the pan-cancer T-cell literature but matching no published list. RETAINED as a marker '
   'panel on the same basis as Cytotoxicity: the name states what the genes are.',
 'Cytotoxicity':
   'Canonical granzyme/perforin cytotoxic effector markers. No publication defines this list. RETAINED as a '
   'marker panel: the name states what the genes are - granzymes, perforin, granulysin, NKG7, KLRD1, IFNG - '
   'so it cannot be mistaken for a published signature.',
 'MHC-II antigen presentation':
   'The classical HLA class II genes plus CD74 and the transactivator CIITA. No publication defines this '
   'list. WITHDRAWN on that basis from both the malignant-state characterisation (Supplementary Table S7c) '
   'and the cell-restricted pathways, with no replacement; no state annotation cited it. Interferon-gamma '
   'response (hallmark) and Gavish MP18 Interferon/MHC-II cover the same biology where it is claimed.',
 'SPP1+ TAM':
   'Canonical markers of the SPP1+/TREM2+ lipid-associated macrophage programme. No publication defines this '
   'list. Never passed the compartment-restriction filter, and now removed from the candidate pathways. The '
   'atlas population of the same name is unaffected: it is named from its own marker genes, not from this list.',
 'M2-like / CCL18 TAM':
   'Canonical markers of the CCL18+/FOLR2+ tissue-resident-like macrophage programme. No publication defines '
   'this list. WITHDRAWN from the cell-restricted pathways: "M2-like" invokes the M1/M2 polarisation scheme, '
   'which these genes do not implement - they are resident FOLR2+ macrophage markers - so the name would have '
   'to be corrected rather than merely sourced. The hallmark inflammatory, complement and interferon-gamma '
   'sets already cover myeloid signalling in that compartment.',
 'myCAF':
   'Canonical myofibroblastic CAF markers (contractile and matrix genes), after the myCAF/iCAF distinction of '
   'Elyada et al., Cancer Discov 9:1102-1123 (2019), which does not publish this gene list. Never passed the '
   'compartment-restriction filter, and now removed from the candidate pathways.',
 'iCAF':
   'Named for the inflammatory CAF of the same myCAF/iCAF distinction, which does not publish a gene list. '
   'WITHDRAWN from the cell-restricted pathways: these genes (PI16, DPT, CCDC80, CFD, C7) are closer to the '
   'universal/adventitial fibroblast markers than to the IL6/CXCL1 iCAF phenotype, so the name misdescribes '
   'the list. Matrix remodelling and the hallmark TGF-beta and EMT sets remain for that compartment.',
 'Matrix remodelling':
   'Canonical fibrillar collagen, proteoglycan and matrix-protease genes. No publication defines this list. '
   'RETAINED as a marker panel: the name states what the genes are.',
 'Tip-cell angiogenesis':
   'Canonical endothelial tip-cell markers. No publication defines this list. RETAINED as a marker panel: '
   'the name states what the genes are, and ESM1, APLN, ANGPT2 and PGF are the established tip-cell genes.',
}


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    GS = json.load(open(USED))
    HM = json.load(open(HALL))
    rows = []

    rows.append(dict(
        gene_set='MSigDB Hallmark collection (50 sets)', provenance_class='published',
        source=('Enrichr library "MSigDB_Hallmark_2020" (local copy '
                f'data/raw/annotations/MSigDB_Hallmark_2020.json, SHA-256 {sha256(HALL)[:16]}), a re-export '
                'of the MSigDB hallmark collection of Liberzon et al., Cell Syst 1:417-425 (2015)'),
        exact_source_gene_list='50 sets as distributed; not reproduced here (see the source file)',
        n_genes_published=sum(len(v) for v in HM.values()), n_genes_retained=sum(len(v) for v in HM.values()),
        symbol_updates_exclusions='none; used as distributed', scoring_method=SCORE_BULK,
        deviations_from_published=('The set names follow the Enrichr library, not MSigDB\'s own '
                                   'HALLMARK_* identifiers, and the library is dated 2020; the MSigDB '
                                   'release it was exported from is not recorded in the file.')))

    for name, (cls, src, lst, npub, sym, dev) in P.items():
        if name not in GS:
            raise SystemExit(f'{name!r} not in gene_sets_used.json')
        rows.append(dict(gene_set=name, provenance_class=cls, source=src, exact_source_gene_list=lst,
                         n_genes_published=npub, n_genes_retained=len(GS[name]),
                         symbol_updates_exclusions=sym, scoring_method=SCORE_BULK,
                         deviations_from_published=dev))

    for name, note in ADHOC.items():
        if name not in GS:
            raise SystemExit(f'{name!r} not in gene_sets_used.json')
        rows.append(dict(gene_set=name, provenance_class='ad hoc',
                         source='No single publication; assembled for this study. ' + note,
                         exact_source_gene_list='not applicable - no published list exists',
                         n_genes_published=pd.NA, n_genes_retained=len(GS[name]),
                         symbol_updates_exclusions='not applicable', scoring_method=SCORE_BULK,
                         deviations_from_published=('Not a published signature. It should be read as a '
                                                    'marker panel named for the programme it is meant to '
                                                    'track, and carries no claim of equivalence to any '
                                                    'published set.')))

    T = pd.DataFrame(rows)
    T['genes_used_here'] = [', '.join(GS[g]) if g in GS else '' for g in T.gene_set]
    T.to_csv(f'{OUT}/table_gene_set_provenance.tsv', sep='\t', index=False)
    print(f'wrote {len(T)} rows -> results/v5_provenance/table_gene_set_provenance.tsv')
    print(T.provenance_class.value_counts().to_string())
    hall = {k for k in GS if k.startswith('HM ')}
    if len(hall) != 50:
        print(f'WARNING: {len(hall)} HM-prefixed sets, expected 50')
    miss = set(GS) - set(T.gene_set) - hall
    print('curated sets not covered:', sorted(miss) if miss else 'none')
    print(f'Hallmark sets covered by the collection row: {len(hall)}')


if __name__ == '__main__':
    main()
