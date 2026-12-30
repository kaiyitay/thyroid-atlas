# GSE34289 (Alexander et al. 2012 NEJM, Afirma validation FNAs): RMA of the 49 GPL5175 (HuEx 1.0 ST v2) CEL files
# to gene level. The 318 GPL14961 (custom AfirmaT) arrays expose only ~2,450 identifiable probesets (~175 genes;
# the remaining 53,803 probesets are anonymised), so for those the GEO series-matrix values are used instead.
root <- file.path(dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))), "..", "..")
.libPaths(c(file.path(root, ".Rlib"), .libPaths()))
suppressMessages({ library(oligo); library(pd.huex.1.0.st.v2); library(huex10sttranscriptcluster.db); library(AnnotationDbi) })
d <- file.path(root, "data/raw/GSE34289")
sm <- readLines(gzfile(file.path(d, "matrix/GSE34289-GPL5175_series_matrix.txt.gz")))
gsm <- gsub('"', "", strsplit(grep("^!Sample_geo_accession", sm, value = TRUE), "\t")[[1]][-1])
cels <- file.path(d, "extracted", paste0(gsm, ".CEL.gz"))
stopifnot(all(file.exists(cels)))
raw <- read.celfiles(cels, pkgname = "pd.huex.1.0.st.v2")
# RMA (background, quantile normalisation, log2, median polish) done step by step with preprocessCore:
# oligo::rma() segfaults inside basicRMA on this machine (Apple silicon), while the preprocessCore routines run fine
library(preprocessCore)
map <- oligo:::getFidMetaProbesetCore(raw)          # probe fid -> transcript cluster
map <- map[order(map$fsetid, map$fid), ]
pm <- exprs(raw)[map$fid, , drop = FALSE]
# background correction one array at a time (it is per-array; the multi-column call crashes on this machine)
for (j in seq_len(ncol(pm))) pm[, j] <- rma.background.correct(pm[, j, drop = FALSE])
# quantile normalisation in plain R (ties averaged as in preprocessCore)
srt <- apply(pm, 2, sort); ref <- rowMeans(srt)
for (j in seq_len(ncol(pm))) pm[, j] <- approx(seq_along(ref), ref, rank(pm[, j], ties.method = "average"))$y
pm <- log2(pm)
cat("background + quantile done\n")
summ <- subColSummarizeMedianpolish(pm, as.character(map$fsetid))
x <- summ; colnames(x) <- sampleNames(raw)
sym <- mapIds(huex10sttranscriptcluster.db, keys = rownames(x), column = "SYMBOL", keytype = "PROBEID", multiVals = "first")
x <- x[!is.na(sym), ]; sym <- sym[!is.na(sym)]
o <- order(rowMeans(x), decreasing = TRUE); x <- x[o, ]; sym <- sym[o]
keep <- !duplicated(sym); g <- x[keep, ]; rownames(g) <- sym[keep]
colnames(g) <- sub("\\.CEL(\\.gz)?$", "", basename(colnames(g)))
write.table(round(g, 4), gzfile(file.path(root, "data/processed/gse34289_huex_gene_rma.tsv.gz")), sep = "\t", quote = FALSE, col.names = NA)
cat("genes:", nrow(g), "samples:", ncol(g), "\n")
