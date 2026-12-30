"""Review table for the seven NMF meta-programme names, as malignant_name_evidence.py does for the
states. Reads; computes nothing.

MP2 and MP4 carry gene-triple names because they failed the coverage threshold, which is a property
of the reference library rather than of the programmes. A programme takes a published name when the
overlap covers >= 25% of the SMALLER of the two gene lists, so against a 200-gene hallmark set a
50-gene programme must share 13 genes, and against the 16-gene TDS it must share 4. The library
holds no adhesion or junction set smaller than 150 genes, and its thyroid sets are 16 and 13 genes
long. MP4 is an adhesion programme facing only 150-200-gene adhesion sets; MP2 is a
thyroid-differentiation and secreted-protein programme sharing 2 genes with a 16-gene thyroid set.

Every number is read from an existing file:
  programme genes        results/v3_states/malignant_metaprogrammes.json
  recurrence             results/v3_states/table_malignant_metaprogrammes.tsv
  enrichment             results/v5_states/table_mp_enrichment.tsv  (all 96 sets, per programme)
  computed names         results/v5_states/table_mp_names.tsv
  naming stability       results/v5_states/table_mp_naming_stability.tsv
  which genes overlap    the reference sets themselves, via metaprogramme_naming.load_sets()
The literature and the biological reading are curation, written here and marked as such.

Nothing here renames a programme, touches a figure or edits the manuscript.

Output: results/v5_states/table_mp_name_review.tsv
"""
import os, sys, json
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_states'
STA = f'{ROOT}/results/v3_states'

# The gene-triple labels that preceded the current programme names, read from the archived drafts under
# results/v3_figures/superseded/manuscript_v3_v4/. Where that text also used a prose label, it is
# given after the triple.
ORIGINAL = {
 'MP1': 'S100A10/KRT19/KRT7 (prose: "the KRT19/S100A10 classical programme")',
 'MP2': 'IGFBP5/ZCCHC12/ARMCX3 (prose: "the IGFBP5/TG differentiated programme")',
 'MP3': 'ATF3/EGR1/KLF6',
 'MP4': 'GLS/FN1/DST',
 'MP5': 'IFITM3/C3/IFI6',
 'MP6': 'CAV1/SLC26A7/ZFP36L2',
 'MP7': 'GDF15/TCEA1/TRIB3',
}

# Genes used to count thyroid follicular-cell identity content. This list is the union of the
# published TDS (ref. 1) and the thyroid genes already used elsewhere in the pipeline; it is a
# counting aid for this table and is not a scored gene set.
THYROID = {'TG', 'TSHR', 'TPO', 'IYD', 'SLC26A4', 'SLC26A7', 'SLC5A5', 'PAX8', 'FOXE1', 'NKX2-1',
           'DIO1', 'DIO2', 'DUOX1', 'DUOX2', 'TFF3', 'GLIS3', 'SLC34A2', 'PCSK2', 'CITED1',
           'IGSF1', 'GPX3', 'PCP4'}

C = {
 'MP1': dict(
  reading='An epithelial keratin / S100 / annexin programme with secreted and matrix genes. KRT19, '
          'KRT7, S100A6, S100A10, S100A11, S100A2, ANXA2, TM4SF1, TACSTD2, CST6, LGALS1, CXCL14 '
          'and FN1.',
  thyroid='KRT19 is a long-standing immunohistochemical marker of papillary carcinoma, but that is '
          'protein-level diagnostic literature about tissue and no citation for it is in this '
          'manuscript\'s reference list. The earlier drafts called MP1 "the KRT19/S100A10 '
          'classical programme" on that basis.',
  pan='Gavish et al. 2023 (ref. 9) EMT-III and EMT-II; hallmark estrogen response late (ref. 11).',
  support='Strongest and most significant published match of the seven after MP3: 15 of 50 genes '
          'shared with Gavish EMT-III (49 genes) at FDR 8e-26, covering 31%. Also 12 genes with '
          'EMT-II at FDR 2e-19. The most recurrent programme in the atlas: 67 programmes, 36 '
          'patients, 9 datasets. Name holds at 71% of the 252 naming settings.',
  caution='SPECULATIVE AS "EMT". The 15 genes shared with Gavish EMT-III are keratins, annexins and '
          'S100 family members (ANXA2, KRT7, KRT18, KRT19, S100A6, S100A10, S100A11, TM4SF1, '
          'TMSB4X and similar) - NOT mesenchymal-transition genes. MP1 contains no VIM, CDH2, '
          'ZEB1/2, SNAI1/2 or TWIST1. Gavish\'s EMT-III happens to carry an epithelial keratin/S100 '
          'block, and that block is what matches. Calling MP1 an EMT programme on this overlap is '
          'the clearest over-reading in the set of seven.',
  proposed='Epithelial keratin/S100 programme'),

 'MP2': dict(
  reading='THYROID FOLLICULAR DIFFERENTIATION AND SECRETED PROTEIN. This programme is not '
          'uninterpretable. Ten of its 50 genes are thyroid follicular-cell identity genes - TG, '
          'TSHR, IYD, SLC26A7, SLC34A2, PCSK2, CITED1, IGSF1, GPX3, PCP4 - and a second block is '
          'secreted and carrier proteins: IGFBP5, IGFBP6, APOE, APOC1, CLU, MGP, SERPINA1, WFDC2, '
          'SFTPB, CHI3L1, TIMP1, together with the cathepsins CTSH and CTSC. CITED1 is a '
          'well-known papillary-carcinoma marker. The earlier drafts read it correctly as "the '
          'IGFBP5/TG differentiated programme".',
  thyroid='The thyroid differentiation score itself (ref. 1, TCGA 2014) and its use to subtype '
          'BRAF-mutant PTC (ref. 5, Boucai 2022). Differentiation structure within PTC at '
          'single-cell resolution: refs 3 (Pu 2021), 4 (Loberg 2026), 10 (Guo 2025).',
  pan='Its leading statistical hits - Gavish MP15 EMT IV, hallmark coagulation, apoptosis, '
      'complement (refs 9, 11) - are all matched on the secreted-protein and protease block '
      '(SERPINA1, TIMP1, CLU, CTSH, APOC1, S100A1), not on their namesake biology. They should not '
      'be used to name it.',
  support='Thyroid identity: 10 of 50 genes, second only to MP6 (11 of 50). Second most recurrent '
          'programme: 58 programmes, 31 patients, 9 datasets. Significantly enriched for the '
          'published 16-gene TDS (TG and TSHR, FDR 0.005). 21 reference sets reach FDR < 0.05.',
  caution='WHY IT FAILED THE BAR, which is the question asked: coverage is computed against the '
          'SMALLER list, and the published TDS has 16 genes, so MP2 would need 4 of them to reach '
          '25%; it has 2 (TG, TSHR), giving 12.5%. Every set it hits harder is 46-200 genes long '
          'and is hit on its secreted/protease block. The descriptive name is therefore an '
          'artefact of the reference library, not a statement that the programme has no biology. '
          'What is genuinely uncertain is how MP2 differs from MP6: they share 11 genes, including '
          'TG, TSHR, IYD, SLC26A7, GPX3 and IGFBP5. MP6 carries the hormone-synthesis machinery '
          'MP2 lacks (TPO, SLC26A4, DIO2, TFF3, SORD, HSD17B6); MP2 carries the IGF-binding, '
          'apolipoprotein and secretory block MP6 lacks. Naming both for thyroid biology would '
          'make them hard to tell apart in a figure.',
  proposed='Thyroid differentiation, secretory (distinct from MP6, which carries hormone synthesis)'),

 'MP3': dict(
  reading='The immediate-early / AP-1 stress response: ATF3, EGR1, KLF6, FOSB, NR4A1, FOS, JUN, '
          'JUNB, ZFP36, IER2, IER3, DUSP1, CDKN1A, DNAJB1, KLF4, BTG2, NFKBIZ, CXCL2, RHOB, HBEGF.',
  thyroid='None needed; this is a general cellular response, not thyroid biology.',
  pan='Gavish MP5 Stress (ref. 9); hallmark TNF-alpha signalling via NF-kB, UV response up, '
      'apoptosis, p53 pathway (ref. 11).',
  support='The cleanest result of the seven. 28 of 50 genes shared with Gavish MP5 Stress (49 '
          'genes) at FDR 2e-60, covering 57% - the highest coverage in the table. 25 genes with '
          'hallmark TNF/NF-kB at FDR 3e-34. The name holds at 100% of the 252 naming settings, the '
          'only programme that never changes. 41 programmes, 32 patients, 9 datasets.',
  caution='Only the standing caveat that an immediate-early programme can be induced by tissue '
          'dissociation as well as by tumour biology; the manuscript already treats stress genes '
          'as a confounder elsewhere (they are excluded from the marker dot plots).',
  proposed='Stress response (keep)'),

 'MP4': dict(
  reading='CELL ADHESION, CELL JUNCTION AND CYTOSKELETON-MATRIX ANCHORING. Not uninterpretable. '
          'Integrins ITGA2, ITGA3, ITGAV; laminin LAMC2 and fibronectin FN1; the desmosome and '
          'hemidesmosome plaque DSP, PPL, DST, PLEC; the tight-junction gene CLDN1; the '
          'cytoskeletal linkers AHNAK, AHNAK2, SYNE2, LMO7, MYO6, CMYA5; and the planar-polarity '
          'gene PRICKLE1. Metabolic and signalling genes sit alongside (GLS, GLUL, NDRG1, MDM2, '
          'AHR, SKIL), and three thyroid genes are present (PAX8, TG, SLC34A2).',
  thyroid='No reference-list citation describes an adhesion/junction programme in malignant '
          'thyrocytes. This would need a new citation or none.',
  pan='Hallmark apical junction and hallmark epithelial-mesenchymal transition (ref. 11); Gavish '
      'MP13 EMT-II (ref. 9).',
  support='The gene content is coherent and reads as one programme rather than a list. It is '
          'enriched for hallmark apical junction (ITGA2, ITGA3, LAMC2, RASA1; FDR 0.013), hallmark '
          'EMT (DST, FN1, ITGA2, ITGAV, LAMC2; FDR 0.003) and Gavish EMT-II (FN1, ITGA3, ITGAV, '
          'LAMC2; FDR 2e-04) - and in each case the matched genes ARE adhesion genes, which is the '
          'opposite of the MP1 and MP2 situation. It is also the programme that the adhesion-marked '
          'state M6 overlaps (4 of its 25 signature genes).',
  caution='WHY IT FAILED THE BAR: its leading statistical hit is hallmark IL-2/STAT5 signalling '
          '(FDR 6e-05), matched on AHNAK, AHR, IGF2R, ITGAV, NDRG1, NFKBIZ and PLEC - a generic '
          'overlap with a 196-gene set, not IL-2 biology, and the naming rule would have taken it '
          'had coverage allowed. The adhesion sets that do fit are 150-200 genes, so a 50-gene '
          'programme can never cover 25% of them: 13 shared genes would be needed and it has 4-5. '
          'Separately, MP4 is the THINNEST of the seven - 10 programmes, 10 patients, 5 datasets, '
          'against 41-67 programmes for MP1-MP3 - so it is the one whose recurrence is weakest and '
          'the one most likely to be revised by more data. That is a reason for caution independent '
          'of its name.',
  proposed='Cell adhesion and junction (flag the weak recurrence: 10 patients, 5 datasets)'),

 'MP5': dict(
  reading='The interferon response: IFITM3, IFI6, GBP1, GBP4, ISG15, IFIT1, IFIT3, MX1, C3, CD74, '
          'SOD2, IL32, together with secreted epithelial genes MUC1, WFDC2, SLPI, PDZK1IP1, MDK.',
  thyroid='None in the reference list for an interferon programme in malignant thyrocytes.',
  pan='Hallmark interferon-gamma and interferon-alpha response (ref. 11); Gavish MP17 and MP18 '
      'Interferon/MHC-II (ref. 9); the T cell-inflamed GEP (ref. 17, Ayers 2017) is in the library '
      'but is not its leading match.',
  support='23 of 50 genes shared with hallmark interferon-gamma response at FDR 2e-30, covering '
          '46%; 19 with Gavish MP17 at FDR 9e-36; 16 with hallmark interferon-alpha at FDR 2e-23. '
          'Interferon is the only reading the genes support. Name holds at 86% of settings.',
  caution='The programme is thin on recurrence - 7 programmes, 7 patients, 4 datasets - and the '
          'interferon type is not resolved: alpha and gamma sets both match strongly and the '
          'genes that match are shared between them. "Interferon response" without alpha or gamma '
          'would be the exact statement; the curator\'s current label says gamma.',
  proposed='Interferon response (consider dropping the "gamma", which the overlap does not resolve)'),

 'MP6': dict(
  reading='Thyroid hormone synthesis and the differentiated follicular cell: TPO, TG, TSHR, IYD, '
          'SLC26A4, SLC26A7, SLC34A2, DIO2, TFF3, GPX3, PCP4, SORD, HSD17B6, with CAV1/CAV2, the '
          'ID family (ID1, ID3, ID4) and the metallothioneins MT1E, MT1F, MT1G, MT1H, MT1X.',
  thyroid='The published TDS (ref. 1, TCGA 2014) and the Reactome thyroxine-biosynthesis set are '
          'the two thyroid-specific sets in the library and MP6 is the only programme that matches '
          'either at the naming bar. PTC differentiation structure: refs 3, 4, 5, 10.',
  pan='Gavish MP39 metal-response (ref. 9), matched on the metallothioneins.',
  support='Highest thyroid-identity content of the seven: 11 of 50 genes. 5 of the 16 TDS genes '
          '(31%, FDR 1e-08) and 4 of the 13 Reactome thyroxine-biosynthesis genes (FDR 6e-07). 18 '
          'of 25 signature genes of state M13 and 17 of 25 of M14 fall in it.',
  caution='The LEAST STABLE name of the seven: it holds at only 48% of the 252 naming settings, '
          'taking "thyroxine biosynthesis" at 29% and a descriptive name at 24%, and it is the one '
          'programme whose name changes with the gene universe. The two candidate names describe '
          'the same biology at different grain, which is why the curator\'s current label, '
          '"thyroid hormone biology", is the honest resolution. Its recurrence is also thin: 6 '
          'programmes, 6 patients, 4 datasets. A separate point: the metallothionein block '
          '(MT1E/F/G/H/X) is a distinct metal-response module riding inside this programme and is '
          'not thyroid hormone biology.',
  proposed='Thyroid hormone biology (keep; it is the right grain for an unstable name)'),

 'MP7': dict(
  reading='The integrated stress response / amino-acid deprivation arm: DDIT3 (CHOP), ATF5, TRIB3, '
          'NUPR1, GDF15, MTHFD2, ARG2, CEBPG, with the amino-acid transporters SLC38A1, SLC3A2, '
          'SLC7A2 and the chaperone HSPD1.',
  thyroid='None in the reference list.',
  pan='Gavish MP7 Stress (in vitro) (ref. 9); hallmark mTORC1 signalling, unfolded protein '
      'response, p53 pathway (ref. 11).',
  support='16 of 50 genes shared with Gavish MP7 (38 genes) at FDR 3e-30, covering 42%; 14 with '
          'hallmark mTORC1 at FDR 8e-15; 7 with the unfolded protein response at FDR 4e-07. The '
          'gene content is a textbook ATF4/CHOP integrated stress response, which is more specific '
          'than "stress".',
  caution='Gavish name it "Stress (in vitro)" because in their data it tracks culture artefact. '
          'These cells were not cultured, so importing that qualifier would import a claim about '
          'provenance that does not apply here - but dropping it hides the reason the published '
          'programme carries it. The thinnest programme of the seven: 4 programmes, 4 patients, 4 '
          'datasets. Distinguishing it from MP3 matters: MP3 is the immediate-early AP-1 response, '
          'MP7 is the ATF4/CHOP amino-acid-deprivation response. They are different pathways and '
          'should not both be called stress.',
  proposed='Integrated stress response (ATF4/CHOP) - more specific than "stress-associated" and '
           'separates it from MP3'),
}

ORDER = [f'MP{i}' for i in range(1, 8)]


def main():
    G = json.load(open(f'{STA}/malignant_metaprogrammes.json'))
    MPt = pd.read_csv(f'{STA}/table_malignant_metaprogrammes.tsv', sep='\t', index_col=0)
    N = pd.read_csv(f'{OUT}/table_mp_names.tsv', sep='\t').set_index('meta_programme')
    S = pd.read_csv(f'{OUT}/table_mp_naming_stability.tsv', sep='\t').set_index('meta_programme')
    E = pd.read_csv(f'{OUT}/table_mp_enrichment.tsv', sep='\t')
    CUR = json.load(open(f'{OUT}/state_annotation.json'))['meta_programmes']

    rows = []
    for m in ORDER:
        e = E[E.meta_programme == m].sort_values('p').head(6)
        enr = '; '.join(f'{r.reference_set} ({int(r.shared_genes)} of {int(r.set_size)}, '
                        f'FDR {r.FDR:.2g})' for _, r in e.iterrows())
        cov = N.coverage[m]
        rows.append({
          'meta_programme': m,
          'original_name': ORIGINAL[m],
          'name_from_the_enrichment_test': N.name[m],
          'current_label_in_figures': CUR[m]['label'],
          'top_20_genes': ', '.join(G[m][:20]),
          'n_thyroid_identity_genes_of_50': len(set(G[m]) & THYROID),
          'recurrence': f'{int(MPt.n_programmes[m])} programmes, {int(MPt.n_samples[m])} samples, '
                        f'{int(MPt.n_patients[m])} patients, {int(MPt.n_datasets[m])} datasets',
          'pathway_enrichment_top6': enr,
          'coverage_of_leading_set': 'did not reach the 25% bar' if pd.isna(cov) else f'{cov:.1%}',
          'naming_stability': f'adopted name holds at {S.published_share[m]:.0%} of 252 settings; '
                              f'{int(S.distinct_names[m])} distinct name(s) across the grid',
          'biological_reading': C[m]['reading'],
          'literature_thyroid_specific': C[m]['thyroid'],
          'literature_pan_cancer': C[m]['pan'],
          'supported': C[m]['support'],
          'speculative_or_caution': C[m]['caution'],
          'proposed_name': C[m]['proposed'],
        })
    T = pd.DataFrame(rows)
    T.to_csv(f'{OUT}/table_mp_name_review.tsv', sep='\t', index=False)
    print(f'wrote {len(T)} rows -> results/v5_states/table_mp_name_review.tsv')
    print(T[['meta_programme', 'current_label_in_figures', 'proposed_name']].to_string(index=False))
    return T


if __name__ == '__main__':
    main()
