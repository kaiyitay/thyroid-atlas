# GSE224719 is deposited only as a Seurat object, so it is exported once to the matrix-market form
# the external-cohort loader reads (data/raw/GSE224719/converted/).
#
# The counts assay is taken as deposited - no filtering, no renormalisation - and the object's cell
# metadata is written alongside it, because external_cohort_qc.py splits the four pre-treatment
# libraries apart on its orig.ident column. The QC applied to these cells is the atlas rule, run by
# that script; nothing is filtered here.
#
#   Rscript scripts/data_preparation/convert_gse224719_seurat.R
suppressPackageStartupMessages({ library(Matrix); library(SeuratObject) })
root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "..", ".."))
d <- file.path(root, "data/raw/GSE224719")
src <- file.path(d, "unpacked/matrix.rds")
out <- file.path(d, "converted")
if (!file.exists(src)) stop("missing ", src, ": run download_geo_datasets.sh first")
dir.create(out, showWarnings = FALSE, recursive = TRUE)

obj <- readRDS(src)
m <- SeuratObject::GetAssayData(obj, assay = "RNA", layer = "counts")
writeMM(as(m, "CsparseMatrix"), file.path(out, "matrix.mtx"))
writeLines(rownames(m), file.path(out, "genes.tsv"))
writeLines(colnames(m), file.path(out, "barcodes.tsv"))
# col.names is left at its default, so the header is one field short and pandas reads the first
# column as the index, exactly as the deposited export was written.
write.table(obj@meta.data, file.path(out, "meta.tsv"), sep = "\t", quote = FALSE)
cat(sprintf("%d genes x %d cells, libraries: %s\n", nrow(m), ncol(m),
            paste(sort(unique(as.character(obj$orig.ident))), collapse = ", ")))
