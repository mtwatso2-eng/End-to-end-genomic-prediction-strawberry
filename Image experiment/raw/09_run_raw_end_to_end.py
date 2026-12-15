"""
Step 9 (image experiment, raw branch): end-to-end accuracy of rrBLUP-predicted raw pixels.

Reads the per-seed predictions written by 08_run_rrblup_raw_features.py (one row per clone,
30,000 pixel columns in the order of the flattened 3 x 100 x 100 image), turns each test clone's
predicted pixels into an image, and scores the extracted traits of that image against the clone means
of the known image traits. Scoring matches the VAE end-to-end step (10_get_correlations.py), so the
raw and VAE rows of the manuscript are directly comparable.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09
Requires:  raw/rawFeatures/{seed}_rrBLUPpredictedRawFeatures.csv (step 08),
           Shared/keys, Shared/fullPhenotypes.csv (step 03), Image experiment/fullImages.pt
Output:    raw/rawEndToEndTraitCorrelations.csv (columns: seed, trait, method, test_r2)
           Method is always "raw-predicted".
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.dirname(EXPERIMENT_DIR)
sys.path.insert(0, IMAGE_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(IMAGE_DIR), "Shared"))
from data_utils import PHENOTYPES_PATH, load_keys  # noqa: E402  (shared data in Shared/)
from image_utils import end_to_end_traits, to_bgr  # noqa: E402  (image helpers)

RAW_PREDICTION_DIR = os.path.join(EXPERIMENT_DIR, "rawFeatures")
OUTPUT_PATH = os.path.join(EXPERIMENT_DIR, "rawEndToEndTraitCorrelations.csv")
METHOD = "raw-predicted"
N_SEEDS = 50
TRAITS = ["LWR", "B", "G", "R", "Redness"]


def raw_prediction_path(seed):
    return os.path.join(RAW_PREDICTION_DIR, f"{seed}_rrBLUPpredictedRawFeatures.csv")


def clone_predicted_images(seed):
    """Predicted pixels of every clone for one seed: (n_clones, 30000) float array, flat 3 x 100 x 100, in [0, 1]."""
    predicted = pd.read_csv(raw_prediction_path(seed)).to_numpy(dtype=np.float64)
    return np.clip(predicted, 0, 1)


def seed_correlations(seed, phenotypes):
    """Test-clone r2 of the raw-predicted end-to-end traits against the known clone means, for one seed."""
    _, test_mask, accession = load_keys(seed)
    test_clones = np.unique(accession[test_mask])

    # Known traits: clone means of the image phenotypes, as in 10_get_correlations.py
    known = phenotypes.groupby(accession).mean().loc[test_clones]
    clone_images = clone_predicted_images(seed)[test_clones]

    # Each predicted clone is one image: traits are taken from the BGR image, as for the VAE step
    end_to_end = pd.DataFrame([end_to_end_traits(to_bgr(image.reshape(-1))) for image in clone_images])

    rows = []
    for trait in TRAITS:
        truth = known[trait].to_numpy()
        predicted = end_to_end[trait].to_numpy()
        test_r2 = np.corrcoef(predicted, truth)[0, 1] ** 2 if np.std(predicted) > 0 else np.nan
        rows.append({"seed": seed, "trait": trait, "method": METHOD, "test_r2": test_r2})
    return rows


def main():
    phenotypes = pd.read_csv(PHENOTYPES_PATH)[TRAITS]

    rows = []
    for seed in range(1, N_SEEDS + 1):
        if not os.path.exists(raw_prediction_path(seed)):
            print(f"seed {seed}: missing raw predictions, skipping")
            continue
        seed_rows = seed_correlations(seed, phenotypes)
        rows.extend(seed_rows)
        print(f"seed {seed}: " + ", ".join(f"{r['trait']} {r['test_r2']:.3f}" for r in seed_rows))

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_PATH, index=False)
    print(f"\nWrote {OUTPUT_PATH} with shape {results.shape}")


if __name__ == "__main__":
    main()
