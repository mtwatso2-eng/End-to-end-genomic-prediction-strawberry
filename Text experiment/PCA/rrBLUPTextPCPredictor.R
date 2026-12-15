# Step 11 (text experiment): rrBLUP prediction of PCA (TruncatedSVD) scores of the raw character codes.
# Run from Python with Rscript (see 11_run_pca_features.py).
#
# Inputs (environment variables set by the Python driver):
#   EXPERIMENT_DIR (this PCA/ folder), SEEDS (comma-separated), N_COMPONENTS, GENO_BIN, GENO_NROW, GENO_NCOL
#   clone_pcs/{seed}_clonePCs.csv: one row per clone (clone order), columns
#     clone, PC1..PCn, train (1/0), test (1/0)
# Outputs: predicted_pcs/{seed}_rrBLUPpredictedPCs_{n}.csv (clone order, n columns)
#          rrBLUPPCCorrelations.csv (seed, component, h2, train_r2, test_r2)

suppressMessages({
  library(rrBLUP)
})

experiment_dir <- Sys.getenv("EXPERIMENT_DIR", unset = getwd())
n_pc <- as.integer(Sys.getenv("N_COMPONENTS", unset = "16"))
seeds <- as.integer(strsplit(Sys.getenv("SEEDS"), ",")[[1]])
pc_dir <- experiment_dir
pc_cols <- paste0("PC", seq_len(n_pc))

# Genomic relationship matrix from the unique individuals (one row per clone, in clone order)
n_row <- as.integer(Sys.getenv("GENO_NROW"))
n_col <- as.integer(Sys.getenv("GENO_NCOL"))
genotypes <- matrix(readBin(Sys.getenv("GENO_BIN"), what = "numeric", n = n_row * n_col, size = 4),
                    nrow = n_row, ncol = n_col, byrow = TRUE)
GRM <- A.mat(genotypes)

correlations <- data.frame(seed = integer(), component = character(), h2 = numeric(),
                           train_r2 = numeric(), test_r2 = numeric())

for (random_seed in seeds) {
  print(random_seed)

  clone_table <- read.csv(file.path(pc_dir, "clone_pcs", paste0(random_seed, "_clonePCs.csv")))
  trainingSet <- clone_table$train == 1
  testingSet <- clone_table$test == 1

  predictedPCs <- matrix(0, nrow = nrow(clone_table), ncol = n_pc, dimnames = list(NULL, pc_cols))
  for (pc in pc_cols) {
    phenotype_vector <- clone_table[[pc]]
    phenotype_hidden <- phenotype_vector
    phenotype_hidden[testingSet] <- NA

    fit <- mixed.solve(y = (phenotype_hidden - mean(phenotype_hidden, na.rm = TRUE)), K = GRM)
    h2 <- fit$Vu / (fit$Vu + fit$Ve)
    gblups <- fit$u + mean(phenotype_hidden, na.rm = TRUE)

    predictedPCs[, pc] <- as.vector(gblups)

    train_r2 <- cor(gblups[trainingSet], phenotype_vector[trainingSet])[1]^2
    test_r2 <- cor(gblups[testingSet], phenotype_vector[testingSet])[1]^2

    correlations <- rbind(correlations, data.frame(seed = random_seed, component = pc,
                                                   h2 = h2, train_r2 = train_r2, test_r2 = test_r2))
  }

  write.csv(predictedPCs,
            file.path(pc_dir, "predicted_pcs", paste0(random_seed, "_rrBLUPpredictedPCs_", n_pc, ".csv")),
            row.names = FALSE)
}

write.csv(correlations, file.path(pc_dir, "rrBLUPPCCorrelations.csv"), row.names = FALSE)
