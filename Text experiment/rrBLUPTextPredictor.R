# Text experiment: rrBLUP prediction of per-image text-derived tables from genotypes.
# One generic driver for step 05 (extracted length and redness), step 06 (ada-002 embeddings) and
# step 07 (raw character codes). Run from Python with Rscript via text_utils.run_rrblup.
#
# Inputs (environment variables set by the Python driver):
#   SHARED_DIR                       Shared/ folder; reads keys/{seed}_trainKey.csv and keys/{seed}_testKey.csv
#   INPUT_CSV, HAS_HEADER            per-image table, one row per image in Shared/fullPhenotypes.csv order
#   COLUMNS                          comma-separated columns to predict (empty = every column)
#   GENO_BIN, GENO_NROW, GENO_NCOL   unique individual genotypes as raw float32 (563 x 49470)
#   OUTPUT_DIR, OUTPUT_NAME          writes {seed}_{OUTPUT_NAME}.csv (clone x trait predictions)
#   CORRELATIONS_PATH                full path of the summary file (h2, train_r2, test_r2 per trait and seed)
#   SEEDS                            comma-separated random seeds
# Each component is fit with rrBLUP::mixed.solve on the GRM from A.mat(), as in the image steps.

suppressMessages({
  library(rrBLUP)
  library(data.table)
  library(magrittr)
  library(dplyr)
})

shared_dir <- Sys.getenv("SHARED_DIR")
input_csv <- Sys.getenv("INPUT_CSV")
has_header <- Sys.getenv("HAS_HEADER") == "TRUE"
columns <- strsplit(Sys.getenv("COLUMNS"), ",")[[1]]
columns <- columns[columns != ""]
output_dir <- Sys.getenv("OUTPUT_DIR")
output_name <- Sys.getenv("OUTPUT_NAME")
correlations_path <- Sys.getenv("CORRELATIONS_PATH")
seeds <- as.integer(strsplit(Sys.getenv("SEEDS"), ",")[[1]])
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
# Parallel workers for the per-component fits (N_CORES env var; defaults to 8)
n_cores <- as.integer(Sys.getenv("N_CORES", unset = "8"))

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

# Per-image table. Column selection happens before any averaging.
phenotypes_all <- fread(input_csv, header = has_header) %>% as_tibble()
if (length(columns) > 0) {
  phenotypes_all <- phenotypes_all %>% select(all_of(columns))
}

correlations <- list()
for (random_seed in seeds) {
  print(random_seed)

  trainKey <- fread(file.path(shared_dir, "keys", paste0(random_seed, "_trainKey.csv")), header = FALSE) %>% as_tibble()
  testKey <- fread(file.path(shared_dir, "keys", paste0(random_seed, "_testKey.csv")), header = FALSE) %>% as_tibble()

  accessions <- trainKey$V1
  accessions[testKey$V1 >= 0] <- testKey$V1[testKey$V1 >= 0]
  if (length(accessions) != nrow(phenotypes_all)) {
    stop("Key and input table have different row counts")
  }

  trainingSet <- takeMean(trainKey, accessions)$V1 >= 0
  testingSet <- takeMean(testKey, accessions)$V1 >= 0
  phenotypes <- takeMean(phenotypes_all, accessions)

  components <- names(phenotypes)

  # Each component is an independent rrBLUP fit on the same GRM, so the fits run in parallel.
  # Results are collected in component order, so the outputs match a serial loop.
  fit_component <- function(j) {
    component <- components[j]
    known <- phenotypes[[component]]
    y <- known
    y[testingSet] <- NA

    fit <- mixed.solve(y = (y - mean(y, na.rm = TRUE)), K = GRM)
    h2 <- fit$Vu / (fit$Vu + fit$Ve)
    gblups <- as.vector(fit$u) + mean(y, na.rm = TRUE)

    list(gblups = gblups,
         row = data.frame(seed = random_seed, trait = component, h2 = h2,
                          train_r2 = cor(gblups[trainingSet], known[trainingSet])[1]^2,
                          test_r2 = cor(gblups[testingSet], known[testingSet])[1]^2))
  }
  fits <- parallel::mclapply(seq_along(components), fit_component, mc.cores = n_cores)
  failed <- vapply(fits, function(f) inherits(f, "try-error"), logical(1))
  if (any(failed)) {
    stop("rrBLUP fit failed for: ", paste(components[failed], collapse = ", "))
  }

  predictions <- matrix(NA_real_, nrow = nrow(phenotypes), ncol = length(components))
  seed_rows <- vector("list", length(components))
  for (j in seq_along(components)) {
    predictions[, j] <- fits[[j]]$gblups
    seed_rows[[j]] <- fits[[j]]$row
  }

  predictions <- as.data.frame(predictions)
  names(predictions) <- components
  write.csv(predictions, file.path(output_dir, paste0(random_seed, "_", output_name, ".csv")), row.names = FALSE)

  correlations[[length(correlations) + 1]] <- bind_rows(seed_rows)
  write.csv(bind_rows(correlations), correlations_path, row.names = FALSE)
}
