"""
Step 9 (image experiment) driver: PCA (TruncatedSVD) of image pixels, reconstruction accuracy,
and genomic prediction of PC scores and of the images decoded from predicted PC scores.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09
For each seed (1..50):
  1. Centre the pixels on the training-image mean and fit sklearn TruncatedSVD with 16 components
     on the training images only (the VAE was also trained on training images only).
  2. Project all images onto the components, reconstruct the test images, and score them with the
     VAE.ipynb reconstruction metrics.
  3. Average PC scores within each clone (clone = unique individual) for rrBLUP.
Then, across seeds:
  4. rrBLUPPCPredictor.R (via Rscript): rrBLUP prediction of the clone-level PC scores.
  5. Decode the predicted PC scores into images and score their traits with the end-to-end
     metrics from getCorrelations.ipynb.

Requires: Shared/keys, Shared/fullGeno.pt, Image experiment/fullImages.pt (paths and helpers in image_utils.py).
Set PCA_SEEDS (comma-separated, e.g. "1,2") to run a subset of seeds.
Outputs (in PCA/):
  components/{seed}_components.npz, clone_pcs/{seed}_clonePCs.csv,
  predicted_pcs/{seed}_rrBLUPpredictedPCs_16.csv, reconstruction_metrics.csv,
  rrBLUPPCCorrelations.csv, endToEndCorrelations.csv
"""
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.dirname(EXPERIMENT_DIR)
sys.path.insert(0, IMAGE_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(IMAGE_DIR), "Shared"))
from data_utils import load_keys, require_geno, unique_individual_genotypes  # noqa: E402
from image_utils import end_to_end_traits, reconstruction_traits, require_images, to_bgr  # noqa: E402

PCA_DIR = EXPERIMENT_DIR
COMPONENT_DIR = os.path.join(PCA_DIR, "components")
CLONE_PC_DIR = os.path.join(PCA_DIR, "clone_pcs")
PREDICTED_PC_DIR = os.path.join(PCA_DIR, "predicted_pcs")
R_SCRIPT = os.path.join(EXPERIMENT_DIR, "rrBLUPPCPredictor.R")
VAE_CORRELATIONS_PATH = os.path.join(IMAGE_DIR, "end-to-end", "rrBLUPembeddingCorrelations.csv")

N_COMPONENTS = 16
N_SEEDS = 50
SEEDS = ([int(s) for s in os.environ["PCA_SEEDS"].split(",")]
         if "PCA_SEEDS" in os.environ else list(range(1, N_SEEDS + 1)))
CLONE_PC_COLS = [f"PC{k}" for k in range(1, N_COMPONENTS + 1)]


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


def reconstruction_row(seed, images, svd, scores, mean, test_mask):
    """Reconstruct the test images from their PC scores and score them with the VAE.ipynb metrics."""
    test_rows = np.where(test_mask)[0]
    recon = np.clip(svd.inverse_transform(scores[test_rows]) + mean, 0, 1)
    original = images[test_rows]

    # Pixel MSE on the [0, 1] scale (as 05_train_vae.py) and on the 0-255 scale (as VAE.ipynb).
    # The 0-255 value is computed in float64 so uint8 subtraction cannot wrap around.
    pixel_mse_01 = np.mean((recon - original) ** 2)
    known, predicted, mse_255 = [], [], []
    for k in range(len(test_rows)):
        orig_bgr = to_bgr(original[k])
        recon_bgr = to_bgr(recon[k])
        mse_255.append(np.mean((orig_bgr.astype(np.float64) - recon_bgr.astype(np.float64)) ** 2))
        known.append(reconstruction_traits(orig_bgr))
        predicted.append(reconstruction_traits(recon_bgr))
    known = pd.DataFrame(known)
    predicted = pd.DataFrame(predicted)

    row = {"seed": seed, "n_test_images": len(test_rows),
           "cumulative_explained_variance": float(svd.explained_variance_ratio_.sum()),
           "pixel_mse_0_1": pixel_mse_01, "pixel_mse_0_255": float(np.mean(mse_255))}
    for trait in known.columns:
        row[f"r2_{trait}"] = np.corrcoef(known[trait], predicted[trait])[0, 1] ** 2
    return row


def fit_pca_for_seed(seed, images):
    """PCA on training images for one seed: save the basis, write clone PC scores, score reconstruction."""
    train_mask, test_mask, accession = load_keys(seed)

    # Centre on the training mean, then TruncatedSVD (which does not centre its input)
    mean = images[train_mask].mean(axis=0)
    centered = images - mean
    svd = TruncatedSVD(n_components=N_COMPONENTS, algorithm="randomized", n_iter=7, random_state=seed)
    svd.fit(centered[train_mask])
    scores = svd.transform(centered)  # (n_images, 16)
    del centered

    np.savez(os.path.join(COMPONENT_DIR, f"{seed}_components.npz"),
             mean=mean.astype(np.float32), components=svd.components_.astype(np.float32))
    write_clone_pcs(seed, scores, accession, train_mask, test_mask)
    return reconstruction_row(seed, images, svd, scores, mean, test_mask)


def run_genomic_prediction():
    """rrBLUP of clone-level PC scores via rrBLUPPCPredictor.R, using the GRM from the unique individuals."""
    # One row per unique individual, ordered by clone label (matches Shared/keys), as in 07_run_rrblup_embeddings.py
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


def end_to_end_correlations(images):
    """Decode rrBLUP-predicted PC scores into images and score the decoded images' traits (test images)."""
    rows = []
    for seed in SEEDS:
        _, test_mask, accession = load_keys(seed)
        test_rows = np.where(test_mask)[0]

        components = np.load(os.path.join(COMPONENT_DIR, f"{seed}_components.npz"))
        mean, basis = components["mean"], components["components"]
        predicted_pcs = pd.read_csv(os.path.join(PREDICTED_PC_DIR, f"{seed}_rrBLUPpredictedPCs_{N_COMPONENTS}.csv"))

        # Every image takes the predicted PC scores of its clone
        row_scores = predicted_pcs.to_numpy(dtype=np.float32)[accession[test_rows]]
        decoded = np.clip(row_scores @ basis + mean, 0, 1)

        known, predicted = [], []
        for k, row in enumerate(test_rows):
            known.append(end_to_end_traits(to_bgr(images[row])))
            predicted.append(end_to_end_traits(to_bgr(decoded[k])))
        known = pd.DataFrame(known)
        predicted = pd.DataFrame(predicted)

        for trait in known.columns:
            rows.append({"seed": seed, "trait": trait,
                         "test_r2": np.corrcoef(predicted[trait], known[trait])[0, 1] ** 2})
        print(f"seed {seed}: end-to-end test r2 " +
              ", ".join(f"{t} {v:.3f}" for t, v in zip(known.columns, [
                  r["test_r2"] for r in rows[-len(known.columns):]])))
    return pd.DataFrame(rows)


def print_summary(reconstruction_metrics, gp_correlations, end_to_end):
    print("\nReconstruction (PCA, mean over seeds):")
    print(reconstruction_metrics.drop(columns="seed").mean().round(4).to_string())

    print("\nGenomic prediction of PC scores (mean test_r2 over seeds, per component):")
    print(gp_correlations.groupby("component")["test_r2"].mean().round(4).to_string())
    print("PCA mean test_r2:", round(gp_correlations["test_r2"].mean(), 4))

    if os.path.exists(VAE_CORRELATIONS_PATH):
        vae = pd.read_csv(VAE_CORRELATIONS_PATH, index_col=0)
        vae = vae[vae["seed"].isin(SEEDS)]
        print("VAE embedding GP mean test_r2 (same seeds):", round(vae["test_r2"].mean(), 4))

    print("\nEnd-to-end test r2 (mean over seeds):")
    print(end_to_end.groupby("trait")["test_r2"].mean().round(4).to_string())


def main():
    total_start = time.time()
    for folder in (COMPONENT_DIR, CLONE_PC_DIR, PREDICTED_PC_DIR):
        os.makedirs(folder, exist_ok=True)

    stage_start = time.time()
    images = torch.load(require_images(), map_location=torch.device("cpu")).type(torch.float32).numpy()
    images = images.reshape(images.shape[0], -1)
    print(f"loaded pixel matrix {images.shape} in {time.time() - stage_start:.1f} s")

    stage_start = time.time()
    reconstruction_rows = []
    for seed in SEEDS:
        seed_start = time.time()
        reconstruction_rows.append(fit_pca_for_seed(seed, images))
        row = reconstruction_rows[-1]
        print(f"seed {seed}: explained var {row['cumulative_explained_variance']:.3f}, "
              f"MSE(0-255) {row['pixel_mse_0_255']:.2f}, "
              + ", ".join(f"{k} {v:.3f}" for k, v in row.items() if k.startswith("r2_"))
              + f" ({time.time() - seed_start:.1f} s)")
    reconstruction_metrics = pd.DataFrame(reconstruction_rows)
    reconstruction_metrics.to_csv(os.path.join(PCA_DIR, "reconstruction_metrics.csv"), index=False)
    print(f"PCA + reconstruction for {len(SEEDS)} seeds: {time.time() - stage_start:.1f} s")

    stage_start = time.time()
    run_genomic_prediction()
    print(f"rrBLUP of PC scores: {time.time() - stage_start:.1f} s")

    stage_start = time.time()
    end_to_end = end_to_end_correlations(images)
    end_to_end.to_csv(os.path.join(PCA_DIR, "endToEndCorrelations.csv"), index=False)
    print(f"end-to-end decoding and scoring: {time.time() - stage_start:.1f} s")

    gp_correlations = pd.read_csv(os.path.join(PCA_DIR, "rrBLUPPCCorrelations.csv"))
    print_summary(reconstruction_metrics, gp_correlations, end_to_end)
    print(f"\ntotal wall-clock time: {time.time() - total_start:.1f} s")


if __name__ == "__main__":
    main()
