"""Review table for the 16 malignant state names: one row per state. Reads; computes nothing.

Each row sets the proposed name against the established evidence for that state. Every number is
read from an existing result file:

  top-10 markers                results/v3_states/state_markers_v2.json
  programme scores/ranks/FDR    results/v5_states/table_state_programme_scores.tsv, collected in
                                results/v3_figures/superseded/malignant_families_2026-12-26/
                                table_malignant_name_evidence.tsv
  NMF meta-programme overlap    results/v3_figures/source_data/SourceData_Fig2.xlsx, sheet Fig2c
  Gavish concordance            results/v5_states/table_state_vs_gavish.tsv, via the same table
  published-set enrichment      the same collected evidence table
  original names                results/v5_states/state_annotation.json

The literature, the for/against reading and the proposed name are curation, written here and marked
as such. Literature is separated into thyroid-specific and pan-cancer, and a claim about a
transcriptional state is separated from a claim about a histological identity: the two are different
kinds of statement and only the first is testable with these data.

Nothing here renames a state, writes an annotation, touches a figure or edits the manuscript.

Output: results/v5_states/table_malignant_name_review.tsv
"""
import os, json
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_states'
ARC = f'{ROOT}/results/v3_figures/superseded/malignant_families_2026-12-26'

# ---------------------------------------------------------------- curation (the author's argument)
# thyroid = evidence from thyroid cancer; pan = evidence from other tumour types or from pan-cancer
# compendia. Where the manuscript's reference list holds nothing for a claim, that is said.
C = {
 'Malignant_4': dict(
  thyroid='KRT19 and KRT7 are long-standing immunohistochemical markers of papillary carcinoma, but '
          'that is protein-level diagnostic literature about tissue, not about a transcriptional '
          'state, and no citation for it is in this manuscript\'s reference list. The '
          'differentiation axis this state sits at the bottom of is thyroid-specific and published: '
          'the 16-gene TDS (ref. 1, TCGA 2014) and its use to subtype BRAF-mutant PTC (ref. 5, '
          'Boucai 2022).',
  pan='Partial EMT is defined in head and neck carcinoma (ref. 8, Puram 2017). EMT-III is a '
      'pan-cancer recurrent programme (ref. 9, Gavish 2023).',
  fore='Lowest thyroid differentiation of the sixteen (TDS -0.57, rank 16/16, FDR 4e-09) and lowest '
       'thyroxine biosynthesis (rank 16/16). Most significant partial-EMT elevation of any state '
       '(+0.41, FDR 2e-04). Strongest NMF concordance in the atlas\'s own data (19 of 25 signature '
       'genes in MP1) and r = 0.91 with Gavish EMT-III, 9 shared genes at FDR 4e-16.',
  against='"Papillary-like" is a histological claim and is not testable here: every one of the '
          'sixteen states is derived from papillary carcinoma, so the word cannot distinguish this '
          'state from any other, and no histological annotation was scored anywhere in this work. '
          'Concordance with EMT-III is resemblance to a programme seen in other tumour types, not '
          'identity with it.',
  proposed='EMT-associated, low-differentiation',
  kind='TRANSCRIPTIONAL STATE - supported'),

 'Malignant_11': dict(
  thyroid='Same TDS axis as M4 (refs 1, 5). No thyroid-specific citation in the reference list for '
          'an EMT-like PTC state at single-cell resolution; refs 3, 4 and 10 describe PTC '
          'dedifferentiation trajectories but this analysis does not score that comparison.',
  pan='EMT-III (ref. 9, Gavish 2023); partial EMT (ref. 8, Puram 2017).',
  fore='Strongest EMT-III concordance of the sixteen: r = 0.93, 11 shared genes, FDR 5e-21, and 21 '
       'of its 25 signature genes fall in MP1, the highest overlap with any meta-programme in the '
       'atlas. Reduced differentiation (TDS -0.42, rank 14/16, FDR 5e-08).',
  against='The partial-EMT score is NOT significantly elevated in this state - it does not appear '
          'among its significant programmes at all - so the EMT reading rests entirely on gene '
          'overlap with a pan-cancer programme, not on a measured EMT score. Every other scored '
          'programme is depressed, so the state may be defined by what it lacks. "Papillary-like" '
          'is untestable here for the reason given for M4.',
  proposed='EMT-associated (gene overlap only; partial-EMT score not elevated)',
  kind='TRANSCRIPTIONAL STATE - partly supported; no name is also defensible'),

 'Malignant_7': dict(
  thyroid='None in the reference list for this phenotype.',
  pan='Partial EMT (ref. 8); EMT-II and EMT-III (ref. 9).',
  fore='Partial EMT +0.16 (FDR 9e-04) and TNF/NF-kB +0.07 (FDR 0.015). 16 of 25 signature genes in '
       'MP1; r = 0.76 with Gavish EMT-II and 7 genes shared with EMT-III (FDR 2e-11).',
  against='Only two of the twelve scored programmes are significant and both effects are small. '
          'Thyroid differentiation is flat (TDS +0.02, rank 8/16, FDR 0.74), so this is neither a '
          'differentiated nor a dedifferentiated state. The original name\'s matrix qualifier had '
          'already been withdrawn for resting on the SPOCK2 marker rather than a matrix score. '
          '"Papillary-like" untestable as for M4.',
  proposed='(none) - marker-based',
  kind='INSUFFICIENT'),

 'Malignant_18': dict(
  thyroid='Squamoid and basal phenotypes are described in poorly differentiated and anaplastic '
          'thyroid carcinoma, but no citation for that is in this manuscript\'s reference list, and '
          'these cells are from untreated papillary carcinoma, not anaplastic. A thyroid-specific '
          'citation would have to be added to support that phenotype.',
  pan='Partial EMT (ref. 8); EMT-II (ref. 9); the hallmark p53 pathway (ref. 11, Liberzon 2015).',
  fore='TP63, KRT17, DSC3, ITGB4, SFN, ITGA2 and S100A2 are a coherent basal-keratinocyte '
       'transcriptional programme, and that is a statement about a programme, not about histology. '
       'Largest mean partial-EMT score of the sixteen (+0.70, FDR 0.009) and second-lowest '
       'differentiation (TDS -0.51, rank 15/16). r = 0.83 with Gavish EMT-II; 9 genes shared with '
       'the hallmark p53 pathway at FDR 1e-10.',
  against='"Basal-like" is read by most readers as a histological or cell-of-origin claim, and '
          'neither is tested: no basal cell population was identified in this atlas and no '
          'histological annotation was scored. The state is present in few patients, which is why '
          'its partial-EMT FDR (0.009) is weaker than M4\'s despite a much larger mean score.',
  proposed='Basal-keratin programme, partial-EMT-high',
  kind='TRANSCRIPTIONAL STATE - supported, but the word "basal" needs the explicit qualifier'),

 'Malignant_1': dict(
  thyroid='TG is a canonical thyrocyte gene and the TDS is thyroid-specific (refs 1, 5).',
  pan='Hallmark oxidative phosphorylation (ref. 11); Gavish MP21 Respiration (ref. 9).',
  fore='TG among its top three markers. Thyroxine biosynthesis +0.14 (rank 7/16) at FDR 0.041, and '
       'oxidative phosphorylation +0.19 (FDR 2e-05).',
  against='The differentiation claim fails its own test: TDS +0.059, rank 7 of 16, FDR 0.429 - not '
          'significant. The thyroxine result is the weakest significant one in the table (FDR '
          '0.041) and is 7th of 16. Gavish concordance is the weakest of the sixteen (r = 0.42) and '
          'the best published set shares only 3 genes (FDR 0.027). Eight of the twelve programmes '
          'are depressed. "Follicular-like" is a histological claim and untestable here.',
  proposed='(none) - marker-based',
  kind='INSUFFICIENT - the original differentiation claim is contradicted'),

 'Malignant_5': dict(
  thyroid='TG among its top three markers; the TDS and the Reactome thyroxine-biosynthesis set are '
          'thyroid-specific (refs 1, 5). Differentiation structure within PTC at single-cell '
          'resolution: refs 3, 4, 10.',
  pan='Gavish MP9 unfolded protein response (ref. 9), weak and not used.',
  fore='Highest thyroxine-biosynthesis score of the sixteen (+0.43, rank 1/16, FDR 2e-08) and third '
       'highest TDS (+0.31, FDR 1e-06). Partial EMT depressed (-0.20). 11 of 25 signature genes in '
       'MP2 and 6 in MP6, the thyroid-hormone programme.',
  against='"Follicular-like" is histological and untestable; the evidence is for a differentiated, '
          'hormone-synthesising transcriptional state, which is a different claim. Only 2 genes are '
          'shared with the published TDS list itself (FDR 0.009) - the high score comes from the '
          'scoring, not from the signature reproducing the list.',
  proposed='Thyroid-differentiated, thyroxine-high',
  kind='TRANSCRIPTIONAL STATE - supported'),

 'Malignant_17': dict(
  thyroid='TSHR is a canonical thyroid differentiation gene and is its third marker; TDS refs 1, 5.',
  pan='Gavish MP10 protein maturation (ref. 9).',
  fore='TDS +0.30 (rank 5/16, FDR 3e-05) and thyroxine +0.26 (rank 5/16, FDR 9e-05). The secretory '
       'reading is carried by the markers themselves - SERPINA1, IGFBP5, TSHR, PCP4, TIMP1, MDK, '
       'CPE, WFDC2 - and by r = 0.57 with Gavish MP10 protein maturation, 4 shared genes at FDR '
       '2e-05. 12 of 25 signature genes in MP2.',
  against='"Follicular-like" is histological and untestable. "Secretory" is a reading of the marker '
          'list plus one pan-cancer concordance, not a scored programme: no secretory gene set was '
          'scored in this manuscript.',
  proposed='Thyroid-differentiated, protein-maturation/secretory',
  kind='TRANSCRIPTIONAL STATE - supported; "secretory" rests on markers and one concordance'),

 'Malignant_14': dict(
  thyroid='PAX8, TSHR and TG are canonical thyroid-identity genes and all three are among its top '
          'ten markers. The TDS is thyroid-specific (refs 1, 5) and the differentiation axis in PTC '
          'is described at single-cell resolution in refs 3, 4 and 10.',
  pan='Gavish MP39 metal-response and MP9 UPR (ref. 9), neither used for the name.',
  fore='Highest thyroid-differentiation score of the sixteen (+0.45, rank 1/16, FDR 4e-05) and '
       'second-highest thyroxine (+0.42). 17 of 25 signature genes fall in MP6, the thyroid-hormone '
       'meta-programme. 4 genes shared with the published TDS list at FDR 3e-07 - the strongest '
       'published-set match of any differentiated state.',
  against='Nothing contradicts it. Note only that "differentiated" is a relative statement: the '
          'score is centred within patient across states, so it ranks this state above the other '
          'states of the same patient and is not an absolute level of differentiation.',
  proposed='Thyroid-differentiated',
  kind='TRANSCRIPTIONAL STATE - strongly supported'),

 'Malignant_13': dict(
  thyroid='IYD, SLC26A7 and HSD17B6 are thyroid-hormone-pathway genes and are among its top ten '
          'markers; TDS refs 1, 5.',
  pan='Gavish MP39 metal-response (ref. 9).',
  fore='TDS +0.39 (rank 2/16, FDR 5e-04) and thyroxine +0.33 (rank 3/16). 18 of 25 signature genes '
       'in MP6. The metallothionein claim is carried by the signature itself: MT1F, MT1X and MT1E '
       'are among the top ten markers (4 of 5 metallothionein genes checked are in the signature), '
       'and 6 genes are shared with Gavish MP39 metal-response at FDR 2e-09.',
  against='Nothing contradicts either part. "Metallothionein-high" is a marker statement, which is '
          'what it says it is.',
  proposed='Thyroid-differentiated, metallothionein-high',
  kind='TRANSCRIPTIONAL STATE - both parts supported'),

 'Malignant_19': dict(
  thyroid='None needed; proliferation is not thyroid-specific.',
  pan='Hallmark E2F targets and G2-M checkpoint (ref. 11); Gavish MP2 cell cycle G1/S (ref. 9).',
  fore='E2F targets +1.97 (FDR 5e-05) and G2-M checkpoint +1.54 (FDR 4e-04), both far above every '
       'other state - the largest programme effects anywhere in the sixteen. r = 0.97 with Gavish '
       'MP2 cell cycle G1/S, 10 shared genes at FDR 7e-19. Markers STMN1, TUBA1B, TYMS, HMGB2, '
       'HELLS, ATAD2, SMC4, PCNA.',
  against='Nothing. The one oddity is that it shares no gene with any of the seven NMF '
          'meta-programmes, because the per-sample factorisation did not recover a cycling '
          'programme in three or more patients - an absence in the NMF, not evidence against the '
          'name.',
  proposed='Cycling',
  kind='TRANSCRIPTIONAL STATE - unambiguous'),

 'Malignant_8': dict(
  thyroid='None in the reference list for an interferon/MHC-II malignant state in thyroid.',
  pan='Gavish MP18 interferon/MHC-II (ref. 9); hallmark interferon-gamma response (ref. 11).',
  fore='Interferon-gamma response +0.12, rank 2 of 16, FDR 0.035. r = 0.71 with Gavish MP18 '
       'interferon/MHC-II, 5 shared genes at FDR 3e-07. CD74 is its top marker.',
  against='"MHC-II-high" is not supported: of the five MHC-II genes checked, only CD74 is in the '
          'signature, and CD74 is the invariant chain, not an MHC-II molecule. No HLA-D gene is '
          'among its markers. The interferon effect is small (+0.12) and its FDR (0.035) is the '
          'weakest of the significant programme claims in this table. The state also has markedly '
          'reduced differentiation (TDS rank 13/16), which the original name did not mention.',
  proposed='Interferon-associated',
  kind='TRANSCRIPTIONAL STATE - the interferon half is supported, the MHC-II half is not'),

 'Malignant_9': dict(
  thyroid='None in the reference list.',
  pan='Hallmark TNF/NF-kB signalling, hypoxia and UPR (ref. 11); Gavish MP22 secreted I and MP16 '
      'MES (ref. 9).',
  fore='TNF/NF-kB +0.28, FDR 4e-07, the second-largest NF-kB effect of the sixteen. Hypoxia +0.09, '
       'UPR +0.05, mTORC1 +0.09, interferon-gamma +0.09, all significant - a coherent stress '
       'response rather than one programme. 4 of 25 signature genes fall in MP3, the atlas\'s own '
       'stress-response meta-programme.',
  against='Its best Gavish match is MP16 MES (glioma) at r = 0.71, a mesenchymal glioma programme, '
          'which the name does not reflect and which should not be read as a lineage statement. '
          'Oxidative phosphorylation is depressed (-0.17).',
  proposed='Stress/NF-kB-associated',
  kind='TRANSCRIPTIONAL STATE - supported'),

 'Malignant_12': dict(
  thyroid='LGALS3 (galectin-3) is a widely used PTC diagnostic marker and is among its top ten, but '
          'that is protein-level diagnostic literature and no citation for it is in the reference '
          'list.',
  pan='Hallmark complement (ref. 11); Gavish MP17 interferon/MHC-II I and MP10 (ref. 9), both weak.',
  fore='6 genes shared with the hallmark complement set at FDR 1e-05. 8 of 25 signature genes in '
       'MP2 and 5 in MP5.',
  against='Of the twelve scored programmes, ten are depressed and the only elevated one is '
          'oxidative phosphorylation at +0.04 (rank 6/16, FDR 0.040) - too small to name a state '
          'on. The best Gavish correlation is r = 0.51, among the weakest of the sixteen. This '
          'state carries the strongest single malignant association with nodal metastasis in the '
          'manuscript (OR 2.80), which is a reason to leave its name uncommitted rather than to '
          'commit it.',
  proposed='(none) - marker-based',
  kind='INSUFFICIENT'),

 'Malignant_16': dict(
  thyroid='PCSK2 and GPX3 are expressed in thyroid tissue, but no citation in the reference list '
          'supports a named thyroid state built on them.',
  pan='Hallmark TNF/NF-kB (ref. 11); Gavish MP38 glutathione and MP15 EMT IV (ref. 9), both weak.',
  fore='TNF/NF-kB +0.11, rank 4 of 16, FDR 0.004 - the one clearly elevated programme.',
  against='Everything else scored is depressed or flat, including thyroid differentiation (+0.01, '
          'FDR 0.74). The best Gavish correlation is r = 0.56 and the best published set shares 3 '
          'genes. One modest programme is not an identity.',
  proposed='(none) - marker-based',
  kind='INSUFFICIENT'),

 'Malignant_6': dict(
  thyroid='SLC27A6 is thyroid-expressed; the TDS is thyroid-specific (refs 1, 5). No reference-list '
          'citation describes an adhesion/cytoskeletal malignant thyrocyte state.',
  pan='Gavish MP29 NPC/OPC (ref. 9) - a neural progenitor programme that should not be read as a '
      'lineage statement here.',
  fore='Thyroid differentiation +0.25 (rank 6/16, FDR 4e-07) and thyroxine biosynthesis +0.17 (rank '
       '6/16, FDR 5e-06), both strongly significant. G2-M checkpoint +0.08 (rank 3/16, FDR 0.011). '
       'Its markers DST, EPHA4, MACF1, ITGAV, MET and CD55 are a coherent adhesion and cytoskeletal '
       'set, and 4 of its 25 signature genes fall in MP4, the adhesion-gene meta-programme.',
  against='Rank 6 of 16 on differentiation sits just below the five states that would carry a '
          'differentiation name (0.45, 0.39, 0.31, 0.31, 0.30 against its 0.246), so naming it '
          'differentiated requires a cut-off that no analysis here sets. The adhesion reading is a '
          'marker reading: no adhesion gene set was scored. Best Gavish match is a neural '
          'programme at r = 0.75, which is not interpretable here.',
  proposed='DECISION NEEDED: either "Differentiated, adhesion-high" or no name. Recommend no name '
           'unless a differentiation tier with a stated cut-off is introduced.',
  kind='AMBIGUOUS - requires a judgement call'),

 'Malignant_2': dict(
  thyroid='The TDS is thyroid-specific (refs 1, 5). None of its top ten markers is a thyroid-'
          'identity gene, which is the difficulty.',
  pan='Hallmark unfolded protein response (ref. 11); Gavish MP29 NPC/OPC (ref. 9), not '
      'interpretable here.',
  fore='Thyroid differentiation +0.31 (rank 4/16, FDR 9e-08) and thyroxine +0.29 (rank 4/16, FDR '
       '9e-08) - squarely inside the differentiated group. Highest unfolded-protein-response score '
       'of the sixteen (+0.16, FDR 3e-06). Seven programmes elevated in all, more than any other '
       'state.',
  against='Its signature is INTS6, ARIH1, NUFIP2, PTPRM, ZBTB20, POLG2, SEMA4A, FRMD3, EIF5, MAFB - '
          'generic RNA-binding, ubiquitin and signalling genes with no thyroid or lineage content, '
          'and it shares just 1 of 25 genes with any meta-programme. A differentiation name on a '
          'state whose own genes carry none of the differentiation programme would rest entirely on '
          'the score. Best published-set match shares 2 genes at FDR 0.018.',
  proposed='DECISION NEEDED: either "Differentiated, UPR-high" or no name. Recommend no name: the '
           'scores are strong but the signature carries no thyroid identity.',
  kind='AMBIGUOUS - requires a judgement call'),
}

ORDER = ['Malignant_4', 'Malignant_11', 'Malignant_7', 'Malignant_18', 'Malignant_1', 'Malignant_5',
         'Malignant_17', 'Malignant_14', 'Malignant_13', 'Malignant_19', 'Malignant_8',
         'Malignant_9', 'Malignant_12', 'Malignant_16', 'Malignant_6', 'Malignant_2']


def main():
    E = pd.read_csv(f'{ARC}/table_malignant_name_evidence.tsv', sep='\t').set_index('state')
    MK = json.load(open(f'{ROOT}/results/v3_states/state_markers_v2.json'))
    NOW = json.load(open(f'{OUT}/state_annotation.json'))['states']

    D = pd.read_excel(f'{ROOT}/results/v3_figures/source_data/SourceData_Fig2.xlsx',
                      sheet_name='Fig2c', header=3)
    D.columns = ['mp'] + [str(c).split('  ')[0] for c in D.columns[1:]]
    D = D.set_index('mp')
    D.index = [str(i).split(' ')[0] for i in D.index]
    OVR = (D.astype(float) * 25).round(0).astype(int).T          # state x MP, genes of 25

    rows = []
    for s in ORDER:
        c, e = C[s], E.loc[s]
        sh = 'M' + s.split('_')[1]
        ov = OVR.loc[sh].sort_values(ascending=False)
        nmf = '; '.join(f'{m} {int(v)}/25' for m, v in ov.items() if v >= 3) or \
              'no meta-programme shares 3 or more of its 25 signature genes'
        rows.append({
          'state_id': s,
          'original_name': e.curated_name,
          'current_marker_based_name': NOW[s]['name'],
          'top_10_markers': ', '.join(MK[s][:10]),
          'reference_programme_scores': e.programmes_significant,
          'differentiation_rank': f'TDS {e.tds_score:+.3f} rank {int(e.tds_rank)}/16 FDR '
                                  f'{e.tds_FDR:.3g}; thyroxine {e.thyroxine_score:+.3f} rank '
                                  f'{int(e.thyroxine_rank)}/16 FDR {e.thyroxine_FDR:.3g}',
          'concordance_our_7_metaprogrammes': nmf,
          'concordance_published_programmes':
              f'Gavish best by correlation: {e.gavish_best_by_correlation} (r = {e.gavish_r:.3f}); '
              f'best by overlap: {e.gavish_best_by_overlap} ({int(e.gavish_shared_genes)} genes); '
              f'best published set: {e.published_set_best} '
              f'({int(e.published_set_shared)} genes, FDR {e.published_set_FDR:.3g})',
          'literature_thyroid_specific': c['thyroid'],
          'literature_pan_cancer': c['pan'],
          'evidence_for_original_name': c['fore'],
          'evidence_against_or_alternative': c['against'],
          'claim_type': c['kind'],
          'proposed_name': c['proposed'],
        })
    T = pd.DataFrame(rows)
    T.to_csv(f'{OUT}/table_malignant_name_review.tsv', sep='\t', index=False)
    print(f'wrote {len(T)} rows -> results/v5_states/table_malignant_name_review.tsv')
    print(T[['state_id', 'original_name', 'proposed_name']].to_string(index=False))
    return T


if __name__ == '__main__':
    main()
