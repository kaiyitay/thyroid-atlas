"""Biological names for the 16 malignant states and the 7 NMF meta-programmes.

The manual names ("Papillary-like", "Follicular-like", "Basal-like", "MHC-II-high") and the seven
manually curated families were withdrawn on 26 Dec 2026: the histological words asserted a
resemblance that was never scored, and the family partition was not carried by the state profiles
(adjusted Rand index 0.10 against an unsupervised cut; archived under
results/v3_figures/superseded/malignant_families_2026-12-26/). The families stay withdrawn. The
curator set the names below on 26 Dec 2026 from the evidence tables (malignant_name_evidence,
metaprogramme_name_evidence); they are applied verbatim.

A name integrates three kinds of evidence and is NOT inherited from the top-ranked enrichment
result:
  (i)   marker-gene biology - what the state's 25-gene signature contains;
  (ii)  reference-programme scores - the 12 published programmes on patient x state pseudobulk,
        centred within patient (malignant_state_characterisation), with FDR and rank among 16;
  (iii) concordance with published programmes - Gavish et al. correlation and overlap, and the
        hypergeometric test against 96 published sets.
Automatic inheritance was rejected because the leading statistical hit is repeatedly matched on a
block of genes that is not the set's namesake biology: M12's strongest match is Hallmark Complement
on CTSB, CTSC, FN1, LGALS3, SERPINA1 and TIMP1 - two cathepsins, a protease inhibitor, a galectin, a
TIMP and fibronectin, and no complement component; MP4's strongest match is Hallmark IL-2/STAT5 on
seven generic genes while its gene content is adhesion. Where the three disagree, `basis` says so
and `evidence_class` records whether a scored programme supports the name or only markers and
concordance do.

Identifiers do not change: every state keeps `Malignant_<n> (<three markers>)` in all tables and
analyses, every figure prints `M<n>` before the biological name, and the meta-programmes keep
MP1-MP7. No signature, score, replication, association or model is affected.

The computed names are not overwritten. table_mp_names.tsv keeps `name` as the test result; `label`
here is what the figures and text say, and metaprogramme_naming / metaprogramme_naming_verification
report the test, its universe, its correction and its sensitivity (Supplementary Tables S6b, S6c).

Output: results/v5_states/state_annotation.json, table_state_annotation.tsv
"""
import os, json
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_states'

# state -> (biological name, evidence class, basis).
# evidence_class: 'score' a scored reference programme carries the name; 'score+concordance' a
# scored programme and a published-programme match agree; 'marker' the name rests on the signature
# genes and, where stated, on concordance, with NO scored gene set for that biology - those three
# are flagged in the Methods so no reader takes them for a tested result.
NAME = {
 'Malignant_1': ('Oxidative metabolism', 'score',
   'Highest oxidative-phosphorylation score of the sixteen (+0.19, rank 1 of 16, FDR 1.5e-05, 25 '
   'patients). Every other scored programme is at or below the malignant mean. The earlier '
   '"Follicular-like" name was withdrawn because thyroid differentiation is NOT elevated in this '
   'state (+0.06, rank 7 of 16, FDR 0.43).'),
 'Malignant_2': ('ER stress', 'score',
   'Highest unfolded-protein-response score of the sixteen (+0.16, rank 1 of 16, FDR 2.6e-06, 26 '
   'patients). Thyroid differentiation is also elevated (+0.31, rank 4, FDR 8.8e-08) but is not '
   'named, because the signature carries no thyroid identity gene - its markers (INTS6, ARIH1, '
   'NUFIP2, PTPRM, ZBTB20) are generic RNA-binding and signalling genes and it shares 1 of 25 '
   'genes with any meta-programme.'),
 'Malignant_4': ('Partial EMT', 'score+concordance',
   'Partial EMT (Puram 2017) +0.41, FDR 2.3e-04, across 25 patients - the most broadly supported '
   'partial-EMT elevation of the sixteen. M18 scores higher (+0.70) but on 9 patients. Lowest '
   'thyroid differentiation of the sixteen (-0.56, rank 16, FDR 4.1e-09). Markers KRT19, KRT7, '
   'S100A10, ANXA2, FN1. CAUTION, stated in the Methods: the Gavish EMT-III concordance (r = 0.91) '
   'is carried by keratins, annexins and S100 genes, and the signature contains 1 of the 30 Puram '
   'partial-EMT genes, so the score and not the gene overlap is what supports this name.'),
 'Malignant_5': ('Thyroxine biosynthesis', 'score',
   'Highest thyroxine-biosynthesis score of the sixteen (Reactome +0.43, rank 1 of 16, FDR '
   '2.1e-08) with thyroid differentiation also elevated (+0.31, FDR 9.7e-07). Markers ARMCX3, TG, '
   'APLP2.'),
 'Malignant_6': ('Cell adhesion', 'marker',
   'MARKER-BASED: no adhesion or junction gene set is among the 12 scored programmes, so this name '
   'is not carried by a score. It rests on the signature - DST, EPHA4, MACF1, CD55, MET, ITGAV - '
   'and on overlap with meta-programme MP4, which is itself an adhesion and junction programme '
   '(integrins, laminin, desmosome plaque). Thyroid differentiation is elevated (+0.25, rank 6, '
   'FDR 4.1e-07) but is not named, because four other states score higher and carry thyroid '
   'identity genes that this one lacks.'),
 'Malignant_7': ('Matrix remodelling', 'marker',
   'MARKER-BASED: no matrix or proteolysis gene set is among the 12 scored programmes. It rests on '
   'the signature, which carries seven secreted matrix-associated and protease-regulatory proteins '
   '- SPOCK2, LTBP4, IGFBP4, IGFBP7, NBL1, CFH, SLPI - together with the ANXA2-S100A10 pair that '
   'forms the pericellular plasminogen receptor, and CAV1/CAV2. Partial EMT is also elevated '
   '(+0.16, FDR 9.4e-04) and is the only scored programme that is; the curator named the signature '
   'rather than that score, to keep one partial-EMT name in the set.'),
 'Malignant_8': ('Interferon response', 'score+concordance',
   'Interferon-gamma response +0.12, rank 2 of 16, FDR 0.035, and the best Gavish match of the '
   'sixteen for an interferon programme (MP18 Interferon/MHC-II, r = 0.71, 5 shared genes). The '
   'earlier "MHC-II-high" half of the name was withdrawn: of the MHC class II genes only CD74 is '
   'in the signature, and CD74 is the invariant chain, not an HLA-D gene.'),
 'Malignant_9': ('Inflammatory stress', 'score',
   'The broadest stress response of the sixteen: TNF/NF-kB +0.28 (FDR 4.1e-07, the highest of the '
   'sixteen), with hypoxia (+0.09), mTORC1 (+0.09), interferon-gamma (+0.09) and the unfolded '
   'protein response (+0.05) all significantly elevated. Markers SERPINA1, CTSB, CHI3L1, CSRNP1, '
   'BHLHE40. Note for the reader: M16 is named for NF-kB and scores lower on it (+0.11); M9 is '
   'named for the breadth of the response rather than for that one programme.'),
 'Malignant_11': ('Low differentiation', 'score',
   'Thyroid differentiation -0.42, rank 14 of 16, FDR 4.6e-08, with thyroxine biosynthesis also '
   'depressed (-0.30) and every other scored programme at or below the malignant mean - the state '
   'is defined by what it lacks. An EMT name was considered and rejected: its Gavish EMT-III '
   'concordance is the strongest in the atlas (r = 0.93, 11 shared genes) but those genes are '
   'keratins, annexins and S100 proteins, the signature contains 0 of the 30 Puram partial-EMT '
   'genes, and the partial-EMT score is NOT elevated.'),
 'Malignant_12': ('Lysosomal protease-high', 'marker',
   'MARKER-BASED: no lysosomal or protease gene set is among the 12 scored programmes. It rests on '
   'the signature - CTSB (its top marker), CTSC, SERPINA1, TIMP1, with LGALS3, B2M and CD74. Its '
   'strongest published match, Hallmark Complement (FDR 1.4e-05), was NOT used to name it: the six '
   'shared genes are CTSB, CTSC, FN1, LGALS3, SERPINA1 and TIMP1 and not one is a complement '
   'component, so the match is to that 200-gene set\'s lysosomal-protease block. Thyroid '
   'differentiation (-0.15) and partial EMT (-0.19) are both modestly depressed.'),
 'Malignant_13': ('Metallothionein-high', 'marker',
   'MARKER-BASED for the metallothionein half: MT1F, MT1X and MT1E are in the top ten markers and '
   'the state shares 6 genes with Gavish MP39 Metal-response (FDR 2e-09), its best published '
   'match, but no metal-response set is scored. Thyroid differentiation IS scored and IS elevated '
   '(+0.39, rank 2 of 16, FDR 4.8e-04); the curator named the distinguishing feature rather than '
   'the shared one, since M14 carries the differentiation name.'),
 'Malignant_14': ('Thyroid-differentiated', 'score+concordance',
   'Highest thyroid-differentiation score of the sixteen (TDS +0.45, rank 1 of 16, FDR 4.4e-05) '
   'with thyroxine biosynthesis also high (+0.42, rank 2, FDR 4.6e-06), and the published 16-gene '
   'TDS is its best matching set. Markers PAX8, TSHR, TG, GPX3. The one state where marker '
   'biology, a scored programme and a published set all point the same way.'),
 'Malignant_16': ('NF-\u03baB response', 'score',
   'TNF/NF-kB signalling is the only elevated programme of the twelve scored (+0.11, rank 4 of 16, '
   'FDR 0.004); six others are depressed and thyroid differentiation is at the malignant mean '
   '(+0.01, FDR 0.74). See the note on M9: that state scores higher on NF-kB but is named for a '
   'broader stress response.'),
 'Malignant_17': ('Secretory', 'marker',
   'MARKER-BASED: no secretory gene set is among the 12 scored programmes. It rests on the '
   'signature - SERPINA1, IGFBP5, TIMP1, MDK, CPE, WFDC2, SFTPB, CLU - and on its best published '
   'match, Gavish MP10 Protein maturation (4 shared genes, r = 0.57). Thyroid differentiation is '
   'also elevated (+0.30, rank 3, FDR 2.6e-05); the curator named the secretory programme because '
   'M14 and M13 already carry the differentiation names.'),
 'Malignant_18': ('Basal epithelial', 'marker',
   'MARKER-BASED, and deliberately "epithelial" rather than "basal-like": the signature is a '
   'coherent basal-keratinocyte block - TP63, KRT17, DSC3, ITGB4, SFN, S100A2, PERP - which is a '
   'transcriptional claim, where "basal-like" would have been a histological one that nothing here '
   'tests. Partial EMT is its highest scored programme (+0.70, FDR 0.009) but rests on 9 patients '
   'against M4\'s 25, which is why M4 and not M18 carries the partial-EMT name.'),
 'Malignant_19': ('Cycling', 'score+concordance',
   'Unambiguous: E2F targets +1.97 (FDR 5.0e-05) and the G2-M checkpoint +1.54 (FDR 3.9e-04), the '
   'two largest programme effects anywhere among the sixteen, and the best Gavish match in the '
   'atlas (MP2 Cell Cycle G1/S, r = 0.97, 10 shared genes). Markers STMN1, TYMS, PCNA, HELLS, '
   'SMC4.'),
}

# Row order for the figures: the state number. Not a grouping - no ordering of the rows can be read
# as a classification, which is what the withdrawn family order did.
NM = json.load(open(f'{ROOT}/results/v3_fna/inputs/state_names.json'))
STATES = sorted(NAME, key=lambda s: int(s.split('_')[1]))
assert len(STATES) == 16, STATES
assert all(s in NM for s in STATES), 'a state is missing from state_names.json'

STATE = {s: dict(name=NM[s],                             # Malignant_4 (KRT19/KRT7/S100A10)
                 markers=NM[s].split('(')[1][:-1],       # KRT19/KRT7/S100A10
                 bio_name=NAME[s][0],                    # Partial EMT
                 # the figures prepend M<number> themselves (figure_style.mal_name)
                 short=NAME[s][0],
                 evidence_class=NAME[s][1],
                 basis=NAME[s][2])
         for s in STATES}

# Publication labels for the seven meta-programmes, set by the curator on 26 Dec 2026 after the
# metaprogramme_name_evidence review. MP1 was "EMT-associated" and is now "Epithelial programme", because its Gavish
# EMT-III match is carried by keratins and S100 genes and the programme contains no VIM, CDH2,
# ZEB1/2, SNAI1/2 or TWIST1. MP2 and MP4 previously carried gene-triple names only because they
# missed the 25% coverage bar, which is a property of the reference library rather than of the
# programmes - the library's thyroid sets are 16 and 13 genes long and it holds no adhesion set
# under 150 genes - and both are now named for their gene content. MP3 and MP7 are separated into
# the immediate-early and the integrated stress responses, which are different pathways. MP5 drops
# "gamma", which the overlap does not resolve (alpha and gamma sets match equally).
MP_LABEL = {
 'MP1': 'Epithelial programme',
 'MP2': 'Secretory differentiation',
 'MP3': 'Immediate-early response',
 'MP4': 'Cell adhesion and junctions',
 'MP5': 'Interferon response',
 'MP6': 'Thyroid hormone synthesis',
 'MP7': 'Integrated stress response',
}

MPT = pd.read_csv(f'{OUT}/table_mp_names.tsv', sep='\t')
MPR = pd.read_csv(f'{OUT}/table_mp_name_review.tsv', sep='\t').set_index('meta_programme')
assert set(MPT.meta_programme) == set(MP_LABEL), 'meta-programme set changed'
MP = {r.meta_programme: dict(label=MP_LABEL[r.meta_programme], computed_name=r['name'],
                             evidence=r.basis,
                             n_patients=int(r.n_patients),
                             genes=MPR.top_20_genes[r.meta_programme],
                             basis=MPR.supported[r.meta_programme])
      for _, r in MPT.iterrows()}

json.dump({'states': STATE, 'state_order': STATES, 'meta_programmes': MP},
          open(f'{OUT}/state_annotation.json', 'w'), indent=1)

pd.DataFrame([dict(state=s, identifier=STATE[s]['name'], markers=STATE[s]['markers'],
                   biological_name=STATE[s]['bio_name'], figure_label=f'M{s.split("_")[1]} '
                   + STATE[s]['short'], evidence_class=STATE[s]['evidence_class'],
                   basis=STATE[s]['basis']) for s in STATES]) \
  .to_csv(f'{OUT}/table_state_annotation.tsv', sep='\t', index=False)

if __name__ == '__main__':
    n_mk = sum(1 for s in STATES if STATE[s]['evidence_class'] == 'marker')
    print(f'named {len(STATE)} malignant states ({len(STATES)-n_mk} carried by a scored programme, '
          f'{n_mk} marker-based) and {len(MP)} meta-programmes; no families')
    for s in STATES:
        print(f'  M{s.split("_")[1]:<3s} {STATE[s]["short"]:26s} {STATE[s]["evidence_class"]:18s} '
              f'{STATE[s]["markers"]}')
    for m in sorted(MP):
        print(f'  {m}  {MP[m]["label"]:28s} {MP[m]["n_patients"]:>2d} patients')
