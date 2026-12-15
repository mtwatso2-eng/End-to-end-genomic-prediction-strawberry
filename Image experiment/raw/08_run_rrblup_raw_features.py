"""
Step 8 (image experiment) driver: rrBLUP prediction of raw pixel features from genotypes.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08
Steps:
  1. Flatten every image to 30,000 pixel features (3 x 100 x 100).
  2. For each seed, average pixels within each clone (clone = unique individual).
  3. Hand the clone means and the GRM inputs to predictingRawImageFeatures.R.

Requires: Shared/keys, Shared/fullGeno.pt, Image experiment/fullImages.pt.
Parallel fitting uses N_WORKERS processes (default 4, about 1.2 GB RAM each).
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(EXPERIMENT_DIR))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(EXPERIMENT_DIR)), "Shared"))
from data_utils import KEYS_DIR, SHARED_DIR, require_geno, unique_individual_index  # noqa: E402
from image_utils import require_images  # noqa: E402  (image paths in Image experiment/)
R_SCRIPT = os.path.join(EXPERIMENT_DIR, "predictingRawImageFeatures.R")
CLONE_MEAN_DIR = os.path.join(EXPERIMENT_DIR, "rawFeatures", "clone_means")
N_SEEDS = 50
N_WORKERS = int(os.environ.get("N_WORKERS", "4"))


def write_clone_means_for_seeds(pixels, geno):
    """Write per-seed clone-mean pixel matrices and train/test membership for R."""
    os.makedirs(CLONE_MEAN_DIR, exist_ok=True)
    n_clones = len(unique_individual_index(geno))
    for seed in range(1, N_SEEDS + 1):
        train_key = np.genfromtxt(os.path.join(KEYS_DIR, f"{seed}_trainKey.csv"), delimiter=",")
        test_key = np.genfromtxt(os.path.join(KEYS_DIR, f"{seed}_testKey.csv"), delimiter=",")

        accessions = train_key.copy()
        accessions[test_key >= 0] = test_key[test_key >= 0]

        # Mean of each pixel within each clone, matching the notebook's takeMean()
        sums = np.zeros((n_clones, pixels.shape[1]), dtype=np.float64)
        counts = np.zeros(n_clones)
        np.add.at(sums, accessions.astype(int), pixels)
        np.add.at(counts, accessions.astype(int), 1)
        means = (sums / counts[:, None]).astype(np.float32)

        means.tofile(os.path.join(CLONE_MEAN_DIR, f"{seed}_cloneMeanPixels.bin"))
        pd.DataFrame({
            "clone": np.arange(n_clones),
            "train": np.where(np.isin(np.arange(n_clones), train_key[train_key >= 0].astype(int)),
                              np.arange(n_clones), -1),
            "test": np.where(np.isin(np.arange(n_clones), test_key[test_key >= 0].astype(int)),
                             np.arange(n_clones), -1),
        }).to_csv(os.path.join(CLONE_MEAN_DIR, f"{seed}_cloneSets.csv"), index=False)
        print(f"seed {seed}: wrote clone means {means.shape}")


def main():
    geno = torch.load(require_geno(), map_location="cpu").type(torch.float32).numpy()
    first_rows = unique_individual_index(geno)
    individuals = geno[first_rows]

    images = torch.load(require_images(), map_location="cpu").type(torch.float32).numpy()
    pixels = images.reshape(images.shape[0], -1)
    del images
    write_clone_means_for_seeds(pixels, geno)
    del pixels

    with tempfile.TemporaryDirectory() as tmp_dir:
        geno_bin = os.path.join(tmp_dir, "unique_geno_float32.bin")
        individuals.astype(np.float32).tofile(geno_bin)

        env = dict(
            os.environ,
            KMP_DUPLICATE_LIB_OK="TRUE",
            EXPERIMENT_DIR=EXPERIMENT_DIR,
            SHARED_DIR=SHARED_DIR,
            N_WORKERS=str(N_WORKERS),
            GENO_BIN=geno_bin,
            GENO_NROW=str(individuals.shape[0]),
            GENO_NCOL=str(individuals.shape[1]),
            RAW_NCOL=str(3 * 100 * 100),
            SEEDS=",".join(str(s) for s in range(1, N_SEEDS + 1)),
        )
        subprocess.run(["Rscript", R_SCRIPT], cwd=EXPERIMENT_DIR, env=env, check=True)


if __name__ == "__main__":
    main()
