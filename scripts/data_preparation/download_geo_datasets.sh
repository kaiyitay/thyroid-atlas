#!/bin/bash
# Download every GEO series the pipeline reads, into the directory layout the loaders expect.
#
# Layout, per series:
#   <ACC>/geo_series_matrix.txt.gz          series metadata, read by sample_provenance.py
#   <ACC>/geo_family.soft.gz                instead of the above for multi-platform series, which
#                                           publish no single series matrix
#   <ACC>/matrix/<ACC>_series_matrix.txt.gz the same metadata where build_sample_annotation.py and
#                                           process_excluded_fna_gse34289.R look for it
#   <ACC>/files/                            unpacked RAW.tar for the four datasets read by the v2
#                                           reader of utils/cell_qc.py
#   <ACC>/extracted/                        unpacked RAW.tar for the datasets read by load_v3
#   <ACC>/download/                         per-sample supplementary files of the external cohort
#   <ACC>/suppl/                            supplementary files fetched individually
#
# Downloads are skipped when the target already exists, so the script can be re-run after an
# interruption. Total download is about 25 GB; unpacked, about 40 GB.
set -u
cd "$(dirname "$0")/../../data/raw"

ftp() { echo "https://ftp.ncbi.nlm.nih.gov/geo/series/${1:0:$((${#1}-3))}nnn/$1"; }

# $1 accession, $2 file name, $3 remote sub-directory (suppl | matrix | soft), $4 local directory
get() {
  local acc=$1 f=$2 sub=$3 dir=${4:-$1}
  mkdir -p "$dir"
  [ -s "$dir/$f" ] || curl -sfL --retry 3 -o "$dir/$f" "$(ftp "$acc")/$sub/$f" \
    || { echo "FAILED $acc/$f"; rm -f "$dir/$f"; }
}

# Series metadata: the single-platform series matrix, kept both at the top level (sample_provenance)
# and under matrix/ (build_sample_annotation).
meta() {
  local acc=$1
  get "$acc" "${acc}_series_matrix.txt.gz" matrix "$acc/matrix"
  mkdir -p "$acc"
  [ -s "$acc/geo_series_matrix.txt.gz" ] && return 0
  [ -s "$acc/matrix/${acc}_series_matrix.txt.gz" ] && \
    cp "$acc/matrix/${acc}_series_matrix.txt.gz" "$acc/geo_series_matrix.txt.gz"
}

# Multi-platform series: no single series matrix exists, so the SOFT family file carries the metadata.
soft() {
  local acc=$1
  get "$acc" "${acc}_family.soft.gz" soft "$acc"
  [ -s "$acc/${acc}_family.soft.gz" ] && mv -f "$acc/${acc}_family.soft.gz" "$acc/geo_family.soft.gz"
}

# RAW.tar -> a flat directory of per-sample files.
untar() {
  local acc=$1 dest=$2
  get "$acc" "${acc}_RAW.tar" suppl "$acc/suppl"
  mkdir -p "$acc/$dest"
  [ -n "$(ls -A "$acc/$dest" 2>/dev/null)" ] || tar -xf "$acc/suppl/${acc}_RAW.tar" -C "$acc/$dest"
}

echo '== atlas datasets: the four read by the v2 reader (files/) =='
# GSE184362  Pu et al. 2021, PTC primary / paratumour / lymph node (10x; mtx triplets)
# GSE281736  Guo et al. 2025, PTC primary and paratumour (10x; mtx triplets)
# GSE191288  bilateral PTC (10x; per-sample .h5)
# GSE274674  BD Rhapsody, one file per sample tag (DBEC MolsPerCell)
for a in GSE184362 GSE281736 GSE191288 GSE274674; do
  meta "$a"; untar "$a" files
done
# These four predate the harmonised sheet and are matched by GSM prefix, so the tar members are used
# as deposited; nothing is renamed.

echo '== atlas datasets: the seven read by load_v3 (extracted/) =='
# GSE193581  Lu et al., PTC / ATC / normal (per-sample UMI tables)
# GSE232237  PTC and ATC, thyrocyte-labelled libraries (per-sample count tables)
# GSE313389  paired PTC libraries (filtered_feature_bc_matrix.h5)
# GSE241184  PTC primary, paratumour and node metastasis (mtx triplets)
# GSE250521  PTC and normal; the single-cell libraries are used, the Visium spots are not
# GSE158291  BD WTA pooled libraries (Expression_Data.st tables)
# GSE163203  Microwell-seq; downloaded because build_sample_annotation.py reads its metadata, then
#            excluded there on depth grounds (see that script for the figures)
for a in GSE193581 GSE232237 GSE313389 GSE241184 GSE250521 GSE158291 GSE163203; do
  meta "$a"; untar "$a" extracted
done

echo '== atlas dataset deposited as combined tables (suppl/) =='
# GSE182416  normal thyroid from seven patients, one combined count table plus its metadata
meta GSE182416
get GSE182416 GSE182416_Thyroid_normal_7samples_54726cells_raw_count.txt.gz suppl GSE182416/suppl
get GSE182416 GSE182416_Thyroid_normal_7samples_metadata.txt.gz             suppl GSE182416/suppl

echo '== external single-cell validation cohort (download/) =='
# Six datasets that played no part in defining the atlas states; see external_cohort_qc.py.
for a in GSE148673 GSE266330 GSE263784 GSE224719; do meta "$a"; done
for a in GSE275233 GSE264080; do soft "$a"; done      # two platforms each, so SOFT family files
# Per-sample supplementary files, listed explicitly because these series mix file conventions.
untar GSE148673 download     # combined_UMIcount_CellTypes_ATC1..5 (submitter UMI tables)
untar GSE275233 download     # barcodes / features / matrix per donor
untar GSE266330 download     # barcodes / features / matrix per bone metastasis
untar GSE264080 download     # <sample>.mtx.gz with separate barcodes / features
untar GSE263784 download     # the single ACME library of the same methods study
untar GSE224719 download     # a Seurat object (.rds.gz); converted below
# GSE224719 is deposited only as a Seurat object. It is unpacked and exported to mtx by
# external_cohort_qc.py's companion step; see the README for the one R command that does it.
mkdir -p GSE224719/unpacked GSE224719/converted
[ -s GSE224719/unpacked/matrix.rds ] && : || \
  { f=$(ls GSE224719/download/*matrix.rds.gz 2>/dev/null | head -1); \
    [ -n "${f:-}" ] && gunzip -c "$f" > GSE224719/unpacked/matrix.rds; }

echo '== bulk and fine-needle-aspirate cohorts =='
# GSE60542  Affymetrix GPL570 primary PTC, N0 vs N1 (external validation of the clinical models)
meta GSE60542
[ -s GSE60542/GSE60542_series_matrix.txt.gz ] || \
  cp GSE60542/matrix/GSE60542_series_matrix.txt.gz GSE60542/GSE60542_series_matrix.txt.gz
[ -s GSE60542/GPL570.annot.gz ] || curl -sfL --retry 3 -o GSE60542/GPL570.annot.gz \
  https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz
# GSE153659  PTC RNA-seq with nodal status (replication cohort); FPKM matrix in the supplement
meta GSE153659
[ -s GSE153659/GSE153659_series_matrix.txt.gz ] || \
  cp GSE153659/matrix/GSE153659_series_matrix.txt.gz GSE153659/GSE153659_series_matrix.txt.gz
get GSE153659 GSE153659_FPKM_Matrix.xlsx suppl GSE153659
# GSE218743  single-cell fine-needle aspirates (CD45+), the single-cell FNA reference
meta GSE218743
get GSE218743 GSE218743_irae_ht_integrated_counts.csv.gz   suppl GSE218743/suppl
get GSE218743 GSE218743_irae_ht_integrated_metadata.csv.gz suppl GSE218743/suppl
# GSE34289  Alexander et al. 2012, Afirma validation aspirates. Two platforms: the 49 GPL5175
#           (Human Exon 1.0 ST) arrays are re-processed from CEL, and the 318 custom GPL14961
#           arrays are used only through the GEO series-matrix values, because that platform
#           exposes about 2,450 identifiable probesets (~175 genes).
mkdir -p GSE34289/matrix
for p in GPL14961 GPL5175; do
  get GSE34289 "GSE34289-${p}_series_matrix.txt.gz" matrix GSE34289/matrix
  [ -s "GSE34289/GSE34289-${p}_series_matrix.txt.gz" ] || \
    cp "GSE34289/matrix/GSE34289-${p}_series_matrix.txt.gz" "GSE34289/GSE34289-${p}_series_matrix.txt.gz"
done
untar GSE34289 extracted
# process_excluded_fna_gse34289.R reads the GPL5175 series matrix and extracted/<GSM>.CEL.gz; the
# GPL14961 series matrix is kept because the masked-probeset count that justifies the exclusion
# (dataset_census.py) is read off it.

echo '== Human Protein Atlas (blood-cell expression, used by the aspirate retention filter) =='
mkdir -p HPA
[ -s HPA/proteinatlas.tsv ] || { curl -sfL --retry 3 -o HPA/proteinatlas.tsv.zip \
  https://www.proteinatlas.org/download/proteinatlas.tsv.zip && \
  unzip -o -q HPA/proteinatlas.tsv.zip -d HPA; }

echo
echo 'GEO downloads done. TCGA-THCA and the cBioPortal reference tables:'
echo '  python3 scripts/data_preparation/download_tcga_thca.py'
echo 'Remaining external references (Reactome, Ensembl, hallmark sets, published supplements):'
echo '  bash scripts/data_preparation/download_reference_data.sh'
