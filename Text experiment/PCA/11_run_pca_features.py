"""
Step 11 (text experiment) driver: PCA (TruncatedSVD) of the raw character codes of the text
descriptions, reconstruction accuracy, genomic prediction of PC scores, and end-to-end text prediction.

Mirrors Image experiment/PCA/09_run_pca_features.py, with two differences:
  - The PCA basis is fit on the TEST-set descriptions of each seed (the image PCA fits on training images).
  - Decoding is direct: predicted PC scores -> character codes -> text (codes_to_text), so vec2text is not needed.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10 -> 11
For each seed (1..50):
  1. Centre the character codes on the test-image mean and fit TruncatedSVD with 16 components
     on test images only.
  2. Project all images onto the components, reconstruct the test images, and score them.
  3. Average PC scores within each clone (clone = unique individual) for rrBLUP.
Then, across seeds:
  4. rrBLUPTextPCPredictor.R (via Rscript): rrBLUP prediction of the clone-level PC scores.
  5. Decode the predicted PC scores into text, ask the chat model for length and redness (the same
     prompt as step 02), and score them against the clone means of the known traits. A shuffled
     control is scored too.

Requires: OPENAI_API_KEY; Text experiment/rawTextFeatures.csv (step 03), Text experiment/textPhenotypes.csv
          (steps 01-02), Shared/keys, Shared/fullGeno.pt
Set PCA_SEEDS (comma-separated, e.g. "1,2") to run a subset of seeds.
Outputs (in Text experiment/PCA/):
  components/{seed}_components.npz, clone_pcs/{seed}_clonePCs.csv,
  predicted_pcs/{seed}_rrBLUPpredictedPCs_16.csv, reconstruction_metrics.csv,
  rrBLUPPCCorrelations.csv, endToEndTextPCACorrelations.csv
Note: step 5 makes one chat-model call per test clone per seed, so a full run makes many API requests.
"""
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.decomposition import TruncatedSVD

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
TEXT_DIR = os.path.dirname(EXPERIMENT_DIR)
sys.path.insert(0, TEXT_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(TEXT_DIR), "Shared"))
from data_utils import load_keys, require_geno, unique_individual_genotypes  # noqa: E402
from text_utils import (EXTRACTED_TRAITS, RAW_TEXT_FEATURES_PATH, TEXT_PHENOTYPES_PATH,  # noqa: E402
                        codes_to_text, extract_length_redness, get_openai_client)

PCA_DIR = EXPERIMENT_DIR
COMPONENT_DIR = os.path.join(PCA_DIR, "components")
CLONE_PC_DIR = os.path.join(PCA_DIR, "clone_pcs")
PREDICTED_PC_DIR = os.path.join(PCA_DIR, "predicted_pcs")
R_SCRIPT = os.path.join(EXPERIMENT_DIR, "rrBLUPTextPCPredictor.R")
END_TO_END_PATH = os.path.join(PCA_DIR, "endToEndTextPCACorrelations.csv")
RAW_CORRELATIONS_PATH = os.path.join(TEXT_DIR, "rrBLUPRawFeaturesCorrelations.csv")

N_COMPONENTS = 16
N_SEEDS = 50
SEEDS = ([int(s) for s in os.environ["PCA_SEEDS"].split(",")]
         if "PCA_SEEDS" in os.environ else list(range(1, N_SEEDS + 1)))
CLONE_PC_COLS = [f"PC{k}" for k in range(1, N_COMPONENTS + 1)]
CODE_MAX = 255  # character codes are kept in 0-255, as codes_to_text expects

def write_clone_pcs(seed, scores, accession, train_mask, test_mask):
    """Clone-level PC scores (mean over each clone's images) and train/test membership for R."""
    n_clones = int(accession.max()) + 1
    clone_table = pd.DataFrame(scores, columns=CLONE_PC_COLS).groupby(accession).mean()
    clone_table = clone_table.reindex(np.arange(n_clones))
    assert clone_table.notna().all().all(), "every clone should have images"
    clone_table.insert(0, "clone", np.arange(n_clones))
    clone_table["train"] = clone_table["clone"].isin(np.unique(accession[train_mask])).astype(int)
    clone_table["test"] = clone_table["clone"].isin(np.unique(accession[test_mask])).astype(int)
    clone_table.to_csv(os.path.join(CLONE_PC_DIR, f"{seed}_clonePCs.csv"), index=False)


def reconstruction_row(seed, codes, svd, scores, mean, test_mask):
    """Reconstruct the test descriptions' character codes from their PC scores and score them."""
    test_rows = np.where(test_mask)[0]
    recon = np.clip(svd.inverse_transform(scores[test_rows]) + mean, 0, CODE_MAX)
    original = codes[test_rows]

    # Character codes are integers, so a position is correct when its rounded reconstruction matches
    code_mse = float(np.mean((recon - original) ** 2))
    code_accuracy = float(np.mean(np.round(recon) == original))
    exact_text_match = float(np.mean([codes_to_text(recon[k]) == codes_to_text(original[k])
                                      for k in range(len(test_rows))]))
    return {"seed": seed, "n_test_images": len(test_rows),
            "cumulative_explained_variance": float(svd.explained_variance_ratio_.sum()),
            "code_mse": code_mse, "code_accuracy": code_accuracy, "exact_text_match": exact_text_match}


def fit_pca_for_seed(seed, codes):
    """PCA on test-set descriptions for one seed: save the basis, write clone PC scores, score reconstruction."""
    train_mask, test_mask, accession = load_keys(seed)

    # Centre on the test mean, then TruncatedSVD (which does not centre its input)
    mean = codes[test_mask].mean(axis=0)
    centered = codes - mean
    svd = TruncatedSVD(n_components=N_COMPONENTS, algorithm="randomized", n_iter=7, random_state=seed)
    svd.fit(centered[test_mask])
    scores = svd.transform(centered)  # (n_images, 16)
    del centered

    np.savez(os.path.join(COMPONENT_DIR, f"{seed}_components.npz"),
             mean=mean.astype(np.float32), components=svd.components_.astype(np.float32))
    write_clone_pcs(seed, scores, accession, train_mask, test_mask)
    return reconstruction_row(seed, codes, svd, scores, mean, test_mask)

def run_genomic_prediction():
    """rrBLUP of clone-level PC scores via rrBLUPTextPCPredictor.R, using the GRM from the unique individuals."""
    # One row per unique individual, ordered by clone label (matches Shared/keys), as in step 06
    geno = torch.load(require_geno(), map_location=torch.device("cpu")).type(torch.float32).numpy()
    individuals = unique_individual_genotypes(geno).astype(np.float32)
    del geno

    n_clone_rows = len(pd.read_csv(os.path.join(CLONE_PC_DIR, f"{SEEDS[0]}_clonePCs.csv")))
    assert individuals.shape[0] == n_clone_rows, "clone labels must match the genotype rows"

    with tempfile.TemporaryDirectory() as tmp_dir:
        geno_bin = os.path.join(tmp_dir, "unique_geno_float32.bin")
        individuals.tofile(geno_bin)

        env = dict(
            os.environ,
            KMP_DUPLICATE_LIB_OK="TRUE",
            EXPERIMENT_DIR=EXPERIMENT_DIR,
            N_COMPONENTS=str(N_COMPONENTS),
            SEEDS=",".join(str(s) for s in SEEDS),
            GENO_BIN=geno_bin,
            GENO_NROW=str(individuals.shape[0]),
            GENO_NCOL=str(individuals.shape[1]),
        )
        subprocess.run(["Rscript", R_SCRIPT], cwd=EXPERIMENT_DIR, env=env, check=True)


def end_to_end_correlations(client):
    """Decode rrBLUP-predicted PC scores into text and score the length and redness read from it (test clones)."""
    phenotypes = pd.read_csv(TEXT_PHENOTYPES_PATH)[EXTRACTED_TRAITS]
    rows = []
    for seed in SEEDS:
        _, test_mask, accession = load_keys(seed)
        test_clones = np.unique(accession[test_mask])

        known = pd.DataFrame(phenotypes.to_numpy(), columns=EXTRACTED_TRAITS).groupby(accession).mean()
        truth = known.loc[test_clones, EXTRACTED_TRAITS].reset_index(drop=True)

        components = np.load(os.path.join(COMPONENT_DIR, f"{seed}_components.npz"))
        mean, basis = components["mean"], components["components"]
        predicted_pcs = pd.read_csv(os.path.join(PREDICTED_PC_DIR, f"{seed}_rrBLUPpredictedPCs_{N_COMPONENTS}.csv"))

        # Each test clone: predicted PC scores -> character codes -> text
        clone_scores = predicted_pcs.to_numpy(dtype=np.float32)[test_clones]
        decoded_codes = np.clip(clone_scores @ basis + mean, 0, CODE_MAX)
        decoded_text = [codes_to_text(codes) for codes in decoded_codes]
        predicted = pd.DataFrame([extract_length_redness(client, text) for text in decoded_text],
                                 columns=EXTRACTED_TRAITS)

        original = {"Random_Seed": seed, "Type": "Original"}
        shuffled_truth = truth.sample(frac=1, random_state=seed).reset_index(drop=True)
        shuffled = {"Random_Seed": seed, "Type": "Shuffled"}
        for col in EXTRACTED_TRAITS:
            ok = predicted[col].notna()
            original[col] = pearsonr(predicted[col][ok], truth[col][ok]).statistic ** 2
            shuffled[col] = pearsonr(predicted[col][ok], shuffled_truth[col][ok]).statistic ** 2
        rows.extend([original, shuffled])
        print(f"seed {seed} done")
    return pd.DataFrame(rows)

def print_summary(reconstruction_metrics, gp_correlations, end_to_end):
    print("\nReconstruction (text PCA, mean over seeds):")
    print(reconstruction_metrics.drop(columns="seed").mean().round(4).to_string())

    print("\nGenomic prediction of PC scores (mean test_r2 over seeds, per component):")
    print(gp_correlations.groupby("component")["test_r2"].mean().round(4).to_string())
    print("Text PCA mean test_r2:", round(gp_correlations["test_r2"].mean(), 4))

    if os.path.exists(RAW_CORRELATIONS_PATH):
        raw = pd.read_csv(RAW_CORRELATIONS_PATH)
        raw = raw[raw["seed"].isin(SEEDS)]
        print("Raw character-code GP mean test_r2 (same seeds):", round(raw["test_r2"].mean(), 4))

    print("\nEnd-to-end test r2 (mean over seeds):")
    print(end_to_end.groupby("Type")[EXTRACTED_TRAITS].mean().round(4).to_string())


def main():
    total_start = time.time()
    for folder in (COMPONENT_DIR, CLONE_PC_DIR, PREDICTED_PC_DIR):
        os.makedirs(folder, exist_ok=True)

    stage_start = time.time()
    codes = np.loadtxt(RAW_TEXT_FEATURES_PATH, delimiter=",", dtype=np.float32)
    print(f"loaded character codes {codes.shape} in {time.time() - stage_start:.1f} s")

    stage_start = time.time()
    reconstruction_rows = []
    for seed in SEEDS:
        seed_start = time.time()
        reconstruction_rows.append(fit_pca_for_seed(seed, codes))
        row = reconstruction_rows[-1]
        print(f"seed {seed}: explained var {row['cumulative_explained_variance']:.3f}, "
              f"code accuracy {row['code_accuracy']:.3f}, exact text match {row['exact_text_match']:.3f} "
              f"({time.time() - seed_start:.1f} s)")
    reconstruction_metrics = pd.DataFrame(reconstruction_rows)
    reconstruction_metrics.to_csv(os.path.join(PCA_DIR, "reconstruction_metrics.csv"), index=False)
    print(f"PCA + reconstruction for {len(SEEDS)} seeds: {time.time() - stage_start:.1f} s")

    stage_start = time.time()
    run_genomic_prediction()
    print(f"rrBLUP of PC scores: {time.time() - stage_start:.1f} s")

    stage_start = time.time()
    end_to_end = end_to_end_correlations(get_openai_client())
    end_to_end.to_csv(END_TO_END_PATH, index=False)
    print(f"end-to-end decoding and scoring: {time.time() - stage_start:.1f} s")

    gp_correlations = pd.read_csv(os.path.join(PCA_DIR, "rrBLUPPCCorrelations.csv"))
    print_summary(reconstruction_metrics, gp_correlations, end_to_end)
    print(f"\ntotal wall-clock time: {time.time() - total_start:.1f} s")


if __name__ == "__main__":
    main()

