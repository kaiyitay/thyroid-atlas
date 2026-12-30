#!/bin/bash
# External reference inputs that are not GEO series and not TCGA: pathway definitions, the
# transcript annotation, the hallmark gene sets, and the published supplements.
#
# Files that already exist are left alone, so a re-run cannot silently replace a cached reference
# with a newer database release. The Reactome and hallmark sets are versioned inputs: the published
# analysis used Reactome 99 and the MSigDB Hallmark 2020 collection, and both scripts that consume
# them record the version and a checksum.
set -u
cd "$(dirname "$0")/../../data/raw"
fetch() { [ -s "$2" ] || curl -sfL --retry 3 -o "$2" "$1" || { echo "FAILED $2"; rm -f "$2"; }; }

echo '== Reactome: thyroxine biosynthesis (R-HSA-209968) =='
# Read by reactome_gene_sets.py, which checks the pathway name, the species and the gene count
# before writing the set, and refuses to run if the cached files are missing.
mkdir -p reactome
fetch "https://reactome.org/ContentService/data/query/R-HSA-209968" \
      reactome/R-HSA-209968_pathway.json
fetch "https://reactome.org/ContentService/data/participants/R-HSA-209968/referenceEntities" \
      reactome/R-HSA-209968_referenceEntities.json
[ -s reactome/VERSION ] || curl -sfL --max-time 60 \
  "https://reactome.org/ContentService/data/database/version" -o reactome/VERSION

echo '== Ensembl 110 / GENCODE 44 transcript annotation (gene coordinates for inferCNV) =='
# Read by malignant_cell_calling.py to place genes along the chromosomes.
mkdir -p annotations/gencode_v44
fetch "https://ftp.ensembl.org/pub/release-110/gtf/homo_sapiens/Homo_sapiens.GRCh38.110.gtf.gz" \
      annotations/gencode_v44/Homo_sapiens.GRCh38.110.gtf.gz

echo '== MSigDB hallmark gene sets (Enrichr distribution of the 2020 collection) =='
# Read by metaprogramme_naming.py, malignant_state_characterisation.py and the provenance audit.
if [ ! -s annotations/MSigDB_Hallmark_2020.json ]; then
  curl -sfL --retry 3 --max-time 120 \
    "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020" \
    -o annotations/MSigDB_Hallmark_2020.txt && \
  python3 - <<'PY'
import json
sets = {}
for line in open('annotations/MSigDB_Hallmark_2020.txt'):
    name, _, *genes = line.rstrip('\n').split('\t')
    genes = [g.split(',')[0] for g in genes if g]
    if genes:
        sets[name] = genes
json.dump(sets, open('annotations/MSigDB_Hallmark_2020.json', 'w'), indent=1)
print(f'{len(sets)} hallmark sets written')
PY
fi

echo
echo 'The following inputs are behind publisher or portal pages that refuse automated requests.'
echo 'Download them by hand into the paths shown; every script that needs one checks for it and'
echo 'stops with a clear message if it is absent.'
cat <<'TXT'

  data/raw/Gavish2023_MPs/41586_2023_6130_MOESM5_ESM.xlsx
  data/raw/Gavish2023_MPs/41586_2023_6130_MOESM6_ESM.xlsx
      Gavish et al., Nature 2023, doi:10.1038/s41586-023-06130-4, Supplementary Tables 5 and 6
      (the pan-cancer malignant meta-programmes). MOESM6 holds the gene lists the benchmark reads.

  data/raw/puram2017/<supplement>.pdf
      Puram et al., Cell 2017, doi:10.1016/j.cell.2017.10.044, Supplemental Information PDF, which
      carries Table S7 (the six meta-signatures). puram_pemt_signature.py parses the PDF with
      pdftotext (poppler) and records its SHA-256, so any file name is accepted.

  data/raw/TCGA_PanCanAtlas/absolute_purity.txt
      TCGA_mastercalls.abs_purity.txt from the GDC PanCanAtlas publication page
      (https://gdc.cancer.gov/about-data/publications/pancanatlas), the ABSOLUTE purity and ploidy
      calls. Save it under the name above; the loader keys on the 'array' and 'purity' columns.

  data/raw/annotations/wang2025/ADVS-12-e17672-s008.docx
      Guo et al., Adv Sci 2025;12:e17672 (PMID 40719066), Supporting Information. Table S1 in this
      file is the patient-by-patient check of GSE281736 in sample_provenance.py.

TXT
