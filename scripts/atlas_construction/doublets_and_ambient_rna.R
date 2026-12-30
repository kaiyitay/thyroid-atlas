# Doublets (scDblFinder) and ambient RNA (DecontX), per sample.
#
# scDblFinder (Germain et al. 2021, F1000Research) ranked best in the Xi & Li 2021 benchmark. Run per sample
# (doublets only form within a capture). Expected doublet rate: scDblFinder's default for 10x (~1% per 1,000
# cells recovered, with dbr.sd uncertainty). BD Rhapsody files are per sample tag, so between-tag multiplets
# were already removed by the vendor pipeline; the same default is used for within-tag doublets.
# DecontX (Yang et al. 2020, Genome Biol) estimates each cell's ambient-RNA fraction from the filtered matrix
# (raw droplet matrices are not deposited for these series, so SoupX/CellBender cannot be used). It is run on
# singlets only, after doublet removal, as recommended.
suppressPackageStartupMessages({library(Matrix); library(SingleCellExperiment); library(scDblFinder); library(celda); library(BiocParallel)})
args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args)) args[1] else normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "..", ".."))
# ATLAS_VER must match the Python steps, which default to v3 (v2 = the original four datasets,
# v3_external = the external validation cohort).
samples <- file.path(root, "data/processed", Sys.getenv("ATLAS_VER", "v3"), "samples")
set.seed(1)
todo <- if (length(args) > 1) args[-1] else list.dirs(samples, full.names = FALSE, recursive = FALSE)
for (s in todo) {
  d <- file.path(samples, s)
  if (file.exists(file.path(d, "cell_flags.tsv"))) { message(s, " done, skipping"); next }
  m <- as(readMM(file.path(d, "matrix.mtx")), "CsparseMatrix")
  rownames(m) <- readLines(file.path(d, "genes.tsv")); colnames(m) <- readLines(file.path(d, "barcodes.tsv"))
  m <- round(m)  # DBEC / 10x counts are integers already; guards against float storage
  sce <- SingleCellExperiment(list(counts = m))
  sce <- scDblFinder(sce, BPPARAM = SerialParam(RNGseed = 1))
  flags <- data.frame(barcode = colnames(sce), dbl_score = sce$scDblFinder.score, dbl_class = as.character(sce$scDblFinder.class))
  sing <- sce[, sce$scDblFinder.class == "singlet"]
  sing <- decontX(sing, seed = 1)
  flags$decontX_contamination <- NA
  flags$decontX_contamination[match(colnames(sing), flags$barcode)] <- sing$decontX_contamination
  flags$decontX_cluster <- NA
  flags$decontX_cluster[match(colnames(sing), flags$barcode)] <- as.character(sing$decontX_clusters)
  writeMM(round(decontXcounts(sing)), file.path(d, "decontx_matrix.mtx"))
  writeLines(colnames(sing), file.path(d, "decontx_barcodes.tsv"))
  write.table(flags, file.path(d, "cell_flags.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  message(sprintf("%s: %d cells, %d doublets (%.1f%%), median contamination %.3f", s, ncol(sce),
                  sum(flags$dbl_class == "doublet"), 100 * mean(flags$dbl_class == "doublet"), median(sing$decontX_contamination)))
}
