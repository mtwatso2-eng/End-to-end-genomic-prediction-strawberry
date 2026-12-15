# Installs the R packages used by the rrBLUP predictors (Image experiment and Text experiment).
# Run once from the project root:  Rscript install_R_packages.R
#
# parallel ships with base R and needs no install. rrBLUP is on CRAN.

cran_packages <- c("rrBLUP", "data.table", "magrittr", "dplyr", "readr")

missing <- cran_packages[!vapply(cran_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) {
  install.packages(missing, repos = "https://cloud.r-project.org")
}

still_missing <- cran_packages[!vapply(cran_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(still_missing) > 0) {
  stop("Could not install: ", paste(still_missing, collapse = ", "))
}
cat("All R packages available:", paste(cran_packages, collapse = ", "), "\n")
