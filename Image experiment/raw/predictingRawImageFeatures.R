# Step 8 (image experiment): rrBLUP prediction of raw pixel features from genotypes.
# Run from Python with Rscript (see 08_run_rrblup_raw_features.py).
#
# Inputs (via environment variables set by the Python driver):
#   RAW_BIN          raw float32 matrix of pixel features, one row per image (13922 x 30000)
#   GRM_BIN, GRM_N   not used; the GRM is built from GENO_BIN as in the other predictors
#   GENO_BIN, GENO_NROW, GENO_NCOL  unique individual genotypes (563 x 49470)
#   SHARED_DIR, EXPERIMENT_DIR, N_WORKERS
# Inputs on disk: Shared/keys/{seed}_trainKey.csv, Shared/keys/{seed}_testKey.csv
# Outputs: rawFeatures/{seed}_rrBLUPpredictedRawFeatures.csv (563 x 30000), in this raw/ folder
#          rawFeatures/rrBLUPRawFeaturesCorrelations.csv
#
# Each pixel is fit independently with rrBLUP::mixed.solve on the same GRM, so fitting
# pixels in parallel gives the same results as the serial loop.

suppressMessages({
  library(rrBLUP)
  library(data.table)
  library(parallel)
})

experiment_dir <- Sys.getenv("EXPERIMENT_DIR", unset = getwd())
shared_dir <- Sys.getenv("SHARED_DIR")
n_workers <- as.integer(Sys.getenv("N_WORKERS", unset = "4"))
out_dir <- file.path(experiment_dir, "rawFeatures")
dir.create(out_dir, showWarnings = FALSE)

read_float32_matrix <- function(path, nrow, ncol) {
  matrix(readBin(path, what = "numeric", n = nrow * ncol, size = 4),
         nrow = nrow, ncol = ncol, byrow = TRUE)
}

# Genomic relationship matrix from the 563 unique individuals
geno_nrow <- as.integer(Sys.getenv("GENO_NROW"))
geno_ncol <- as.integer(Sys.getenv("GENO_NCOL"))
genotypes <- read_float32_matrix(Sys.getenv("GENO_BIN"), geno_nrow, geno_ncol)
GRM <- A.mat(genotypes)
rm(genotypes)

# Number of raw pixel features per image (3 channels x 100 x 100)
raw_ncol <- as.integer(Sys.getenv("RAW_NCOL"))

seeds <- as.integer(strsplit(Sys.getenv("SEEDS", unset = "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50"), ",")[[1]])

for (random_seed in seeds) {
  print(random_seed)

  # The Python driver writes one clone-mean matrix per seed (563 clones x 30000 pixels),
  # plus the train and test membership of each clone.
  phenotypes <- read_float32_matrix(
    file.path(experiment_dir, "rawFeatures", "clone_means",
              paste0(random_seed, "_cloneMeanPixels.bin")),
    geno_nrow, raw_ncol)
  clone_membership <- read.csv(
    file.path(experiment_dir, "rawFeatures", "clone_means",
              paste0(random_seed, "_cloneSets.csv")))

  trainingSet <- clone_membership$train >= 0
  testingSet <- clone_membership$test >= 0

  fit_pixel <- function(j) {
    y <- phenotypes[, j]
    y_test_hidden <- y
    y_test_hidden[testingSet] <- NA

    fit <- mixed.solve(y = (y_test_hidden - mean(y_test_hidden, na.rm = TRUE)), K = GRM)
    gblups <- fit$u + mean(y_test_hidden, na.rm = TRUE)

    list(
      prediction = as.vector(gblups),
      h2 = fit$Vu / (fit$Vu + fit$Ve),
      train_r2 = cor(gblups[trainingSet], y[trainingSet])^2,
      test_r2 = cor(gblups[testingSet], y[testingSet])^2
    )
  }

  results <- mclapply(seq_len(ncol(phenotypes)), fit_pixel, mc.cores = n_workers)

  predicted <- sapply(results, `[[`, "prediction")
  colnames(predicted) <- paste0("V", seq_len(ncol(predicted)))
  write.csv(predicted, file.path(out_dir, paste0(random_seed, "_rrBLUPpredictedRawFeatures.csv")),
            row.names = FALSE)

  summary_row <- data.frame(seed = random_seed,
                            mean_h2 = mean(sapply(results, `[[`, "h2")),
                            mean_train_r2 = mean(sapply(results, `[[`, "train_r2")),
                            mean_test_r2 = mean(sapply(results, `[[`, "test_r2")))
  write.table(summary_row, file.path(out_dir, "rrBLUPRawFeaturesCorrelations.csv"),
              sep = ",", row.names = FALSE, col.names = !file.exists(file.path(out_dir, "rrBLUPRawFeaturesCorrelations.csv")),
              append = file.exists(file.path(out_dir, "rrBLUPRawFeaturesCorrelations.csv")))
}
