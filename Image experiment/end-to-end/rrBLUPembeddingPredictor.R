# Step 7 (image experiment): rrBLUP prediction of VAE embedding components from genotypes.
# Run from Python with Rscript (see 07_run_rrblup_embeddings.py).
#
# Inputs:  end-to-end/vae_embeddings/{seed}_embedding_16.pt (via the Python driver as CSV),
#          Shared/keys/{seed}_trainKey.csv, Shared/keys/{seed}_testKey.csv,
#          unique individual genotypes from Shared/fullGeno.pt (via the Python driver)
# Outputs: end-to-end/predicted_embeddings/{seed}_rrBLUPpredictedEmbeddings_16.csv,
#          end-to-end/rrBLUPembeddingCorrelations.csv

suppressMessages({
  library(rrBLUP)
  library(data.table)
  library(magrittr)
  library(dplyr)
  library(readr)
})

experiment_dir <- Sys.getenv("EXPERIMENT_DIR", unset = getwd())
shared_dir <- Sys.getenv("SHARED_DIR")
embedding_size <- as.integer(Sys.getenv("EMBEDDING_SIZE", unset = "16"))

takeMean <- function(x, accessions) {
  x %>%
    mutate(Accession = accessions) %>%
    group_by(Accession) %>%
    summarise(across(everything(), ~ mean(.x, na.rm = TRUE))) %>%
    select(!Accession)
}

# Genomic relationship matrix from the unique individuals (one row per clone, 563 rows)
n_row <- as.integer(Sys.getenv("GENO_NROW"))
n_col <- as.integer(Sys.getenv("GENO_NCOL"))
genotypes <- matrix(readBin(Sys.getenv("GENO_BIN"), what = "numeric", n = n_row * n_col, size = 4),
                    nrow = n_row, ncol = n_col, byrow = TRUE)
GRM <- A.mat(genotypes)

correlations <- data.frame(seed = integer(), component = character(), h2 = numeric(),
                           train_r2 = numeric(), test_r2 = numeric())
dir.create(file.path(experiment_dir, "predicted_embeddings"), showWarnings = FALSE)

for (random_seed in 1:50) {
  print(random_seed)

  embedding_csv <- file.path(experiment_dir, "vae_embeddings",
                             paste0(random_seed, "_embedding_", embedding_size, ".csv"))
  if (!file.exists(embedding_csv)) {
    print(paste("missing", embedding_csv, "- skipping"))
    next
  }

  trainKey <- fread(file.path(shared_dir, "keys", paste0(random_seed, "_trainKey.csv")), header = FALSE)
  testKey <- fread(file.path(shared_dir, "keys", paste0(random_seed, "_testKey.csv")), header = FALSE)

  accessions <- trainKey$V1
  accessions[testKey$V1 >= 0] <- testKey$V1[testKey$V1 >= 0]

  embeddings <- fread(embedding_csv, header = FALSE) %>% tibble()

  trainKey <- takeMean(trainKey, accessions) %>% { .$V1 }
  testKey <- takeMean(testKey, accessions) %>% { .$V1 }
  embeddings <- takeMean(embeddings, accessions)

  components <- names(embeddings)
  trainingSet <- trainKey >= 0
  testingSet <- testKey >= 0

  predictedEmbeddings <- embeddings * 0
  for (component in components) {
    phenotype_vector <- pull(embeddings, component)
    phenotype_vector[testingSet] <- NA

    fit <- mixed.solve(y = (phenotype_vector - mean(phenotype_vector, na.rm = TRUE)), K = GRM)
    h2 <- fit$Vu / (fit$Vu + fit$Ve)
    gblups <- fit$u + mean(phenotype_vector, na.rm = TRUE)

    predictedEmbeddings[[component]] <- as.vector(gblups)

    known <- pull(embeddings, component)
    train_r2 <- cor(gblups[trainingSet], known[trainingSet])[1]^2
    test_r2 <- cor(gblups[testingSet], known[testingSet])[1]^2

    correlations <- rbind(correlations, data.frame(seed = random_seed, component = component,
                                                   h2 = h2, train_r2 = train_r2, test_r2 = test_r2))
  }

  write.csv(correlations, file.path(experiment_dir, "rrBLUPembeddingCorrelations.csv"))
  write.csv(predictedEmbeddings,
            file.path(experiment_dir, "predicted_embeddings",
                      paste0(random_seed, "_rrBLUPpredictedEmbeddings_", embedding_size, ".csv")),
            row.names = FALSE)
}
