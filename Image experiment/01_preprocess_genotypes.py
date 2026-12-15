"""
Step 1 (image experiment): align progeny + parent genotypes to the image-filtered
genotype matrix. Downstream steps use Shared/fullGeno.pt, so no CSV is written.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08
Input:  Image experiment/Progeny_geno.csv, Image experiment/Parent_geno.csv,
        Shared/fullGeno.pt (used as the alignment key)
Output: none on disk; prints the aligned shape
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
SHARED_DIR = os.path.join(os.path.dirname(EXPERIMENT_DIR), "Shared")
sys.path.insert(0, SHARED_DIR)
from data_utils import require_geno  # noqa: E402  (Zenodo download helper in Shared/)

PROGENY_PATH = os.path.join(EXPERIMENT_DIR, "Progeny_geno.csv")
PARENTS_PATH = os.path.join(EXPERIMENT_DIR, "Parent_geno.csv")
OUTPUT_PATH = os.path.join(EXPERIMENT_DIR, "fullGeno.csv")


def find_match_index(row, reference):
    """Return the index of the first row in reference equal to row, or -1."""
    for i in range(reference.shape[0]):
        if np.array_equal(row, reference[i, :]):
            return i
    return -1


def main():
    progeny = pd.read_csv(PROGENY_PATH, index_col=0)
    parents = pd.read_csv(PARENTS_PATH, index_col=0)

    all_data = pd.concat([progeny, parents], axis=1)
    all_data_filtered = all_data.dropna(axis=0).T
    all_data = all_data.T

    filtered_geno = torch.load(require_geno(), map_location=torch.device("cpu")).type(torch.float32)

    all_data_np = all_data.to_numpy()
    all_data_filtered_np = all_data_filtered.to_numpy()
    filtered_geno_np = filtered_geno.numpy()

    key = np.array([find_match_index(row, all_data_filtered_np) for row in filtered_geno_np])

    # Downstream steps read Shared/fullGeno.pt, so the aligned matrix is not written to CSV.
    print(f"Aligned genotypes: shape {all_data_np[key, :].shape}; no CSV written")


if __name__ == "__main__":
    main()
