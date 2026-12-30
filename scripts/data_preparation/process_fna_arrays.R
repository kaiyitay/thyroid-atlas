# RMA-normalise E-MTAB-16876 thyroid FNA arrays (Affymetrix HTA 2.0) to gene level.
.libPaths(c(file.path(dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))), "..", "..", ".Rlib"), .libPaths()))
suppressMessages({ library(oligo); library(pd.hta.2.0); library(hta20transcriptcluster.db); library(AnnotationDbi) })
root <- file.path(dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))), "..", "..")
d <- file.path(root, "data/raw/E-MTAB-16876")
cels <- list.files(file.path(d, "cel"), pattern = "CEL$", full.names = TRUE)
raw <- read.celfiles(cels)
eset <- rma(raw, target = "core")           # transcript-cluster level
x <- exprs(eset)
sym <- mapIds(hta20transcriptcluster.db, keys = rownames(x), column = "SYMBOL", keytype = "PROBEID", multiVals = "first")
x <- x[!is.na(sym), ]; sym <- sym[!is.na(sym)]
# collapse to gene: keep the transcript cluster with highest mean
o <- order(rowMeans(x), decreasing = TRUE); x <- x[o, ]; sym <- sym[o]
keep <- !duplicated(sym); g <- x[keep, ]; rownames(g) <- sym[keep]
colnames(g) <- sub("\\.CEL$", "", basename(colnames(g)))
dir.create(file.path(root, "data/processed"), showWarnings = FALSE)
write.table(round(g, 4), gzfile(file.path(root, "data/processed/emtab16876_fna_gene_rma.tsv.gz")), sep = "\t", quote = FALSE, col.names = NA)
cat("genes:", nrow(g), "samples:", ncol(g), "\n")
