# Install the R packages the four R scripts need, into a project-local library.
#
# The array platform-design packages are large, so they are kept out of the system library:
# .Rlib/ in the repository root, which every R script here puts first on .libPaths().
#
#   Rscript scripts/data_preparation/install_r_packages.R
#
# Versions are listed in r_packages.txt. This script installs current versions; to reproduce the
# reported analyses exactly, install the pinned versions (for example with renv or
# remotes::install_version for CRAN and BiocManager::install(version = ...) for Bioconductor).

root <- normalizePath(file.path(dirname(sub("^--file=", "",
         grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "..", ".."))
lib <- file.path(root, ".Rlib")
dir.create(lib, showWarnings = FALSE, recursive = TRUE)
.libPaths(c(lib, .libPaths()))

cran <- c("Matrix", "BiocManager", "SeuratObject")
bioc <- c("SingleCellExperiment", "scDblFinder", "celda", "BiocParallel",
          "oligo", "preprocessCore", "limma", "AnnotationDbi",
          "pd.hta.2.0", "pd.huex.1.0.st.v2",
          "hta20transcriptcluster.db", "huex10sttranscriptcluster.db")

missing <- function(p) !vapply(p, requireNamespace, logical(1), quietly = TRUE)

if (any(missing(cran)))
  install.packages(cran[missing(cran)], lib = lib, repos = "https://cloud.r-project.org")

if (any(missing(bioc)))
  BiocManager::install(bioc[missing(bioc)], lib = lib, ask = FALSE, update = FALSE)

still <- c(cran, bioc)[missing(c(cran, bioc))]
if (length(still)) stop("not installed: ", paste(still, collapse = ", "))
cat("all R dependencies present in", lib, "\n")
