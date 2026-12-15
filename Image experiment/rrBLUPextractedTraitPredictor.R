# Step 4 (image experiment): rrBLUP prediction of extracted image traits from genotypes.
# Run from Python with Rscript (see 04_run_rrblup_extracted_traits.py) or directly:
#   Rscript rrBLUPextractedTraitPredictor.R
#
# Inputs:  Shared/fullGeno.pt (via the Python driver), Shared/keys/{seed}_trainKey.csv,
#          Shared/keys/{seed}_testKey.csv, Shared/fullPhenotypes.csv
# Outputs: Image experiment/rrBLUPextractedTraitCorrelations.csv,
#          Image experiment/predicted_traits/{seed}_rrBLUPpredictedTraits.csv for seeds 1-50

suppressMessages({
  library(rrBLUP)
  library(data.table)
  library(magrittr)
  library(dplyr)
  library(readr)
})

experiment_dir <- Sys.getenv("EXPERIMENT_DIR", unset = getwd())
shared_dir <- Sys.getenv("SHARED_DIR")

takeMean <- function(x, accessions) {
  x %>%
    mutate(Accession = accessions) %>%
    group_by(Accession) %>%
    summarise(across(everything(), ~ mean(.x, na.rm = TRUE))) %>%
    select(!Accession)
}

# Genomic relationship matrix from the unique individuals (one row per clone, 563 rows).
# The Python driver writes them from Shared/fullGeno.pt as a raw float32 matrix.
n_row <- as.integer(Sys.getenv("GENO_NROW"))
n_col <- as.integer(Sys.getenv("GENO_NCOL"))
genotypes <- matrix(readBin(Sys.getenv("GENO_BIN"), what = "numeric", n = n_row * n_col, size = 4),
                    nrow = n_row, ncol = n_col, byrow = TRUE)
GRM <- A.mat(genotypes)

correlations <- data.frame(seed = integer(), trait = character(), h2 = numeric(),
                           train_r2 = numeric(), test_r2 = numeric())

for (random_seed in 1:50) {
  print(random_seed)

  trainKey <- fread(file.path(shared_dir, "keys", paste0(random_seed, "_trainKey.csv")), header = FALSE)
  testKey <- fread(file.path(shared_dir, "keys", paste0(random_seed, "_testKey.csv")), header = FALSE)

  accessions <- trainKey$V1
  accessions[testKey$V1 >= 0] <- testKey$V1[testKey$V1 >= 0]

  phenotypes <- fread(file.path(shared_dir, "fullPhenotypes.csv"))

  trainKey <- takeMean(trainKey, accessions) %>% { .$V1 }
  testKey <- takeMean(testKey, accessions) %>% { .$V1 }
  phenotypes <- takeMean(phenotypes, accessions)

  traits <- names(phenotypes)

  trainingSet <- trainKey >= 0
  testingSet <- testKey >= 0

  rrBLUPpredictedTraits <- phenotypes * 0
  for (trait in traits) {
    print(trait)

    phenotype_vector <- pull(phenotypes, trait)
    phenotype_vector[testingSet] <- NA

    fit <- mixed.solve(y = (phenotype_vector - mean(phenotype_vector, na.rm = TRUE)), K = GRM)
    h2 <- fit$Vu / (fit$Vu + fit$Ve)
    gblups <- fit$u + mean(phenotype_vector, na.rm = TRUE)

    rrBLUPpredictedTraits[[trait]] <- as.vector(gblups)

    known <- pull(phenotypes, trait)
    train_r2 <- cor(gblups[trainingSet], known[trainingSet])[1]^2
    test_r2 <- cor(gblups[testingSet], known[testingSet])[1]^2

    correlations <- rbind(correlations, data.frame(seed = random_seed, trait = trait,
                                                   h2 = h2, train_r2 = train_r2, test_r2 = test_r2))
  }

  write.csv(correlations, file.path(experiment_dir, "rrBLUPextractedTraitCorrelations.csv"))
  write.csv(rrBLUPpredictedTraits,
            file.path(experiment_dir, "predicted_traits", paste0(random_seed, "_rrBLUPpredictedTraits.csv")),
            row.names = FALSE)
}
