"""
Step 2 (shared by image and text experiments): build 50 random clone-level train/test splits.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08
Input:  Shared/fullGeno.pt
Output: Shared/keys/{seed}_trainKey.csv and Shared/keys/{seed}_testKey.csv for seeds 1..50
        (value = clone index if the clone is in that set, otherwise -1)
"""
import os

import numpy as np
import torch

from data_utils import GENO_PATH, KEYS_DIR, clone_labels, require_geno

N_REPS = 50
TRAIN_SPLIT = 0.8


def main():
    geno = torch.load(require_geno(), map_location=torch.device("cpu")).type(torch.float32).numpy()

    # Identify unique genotypes (clones); cloneIndices maps each row to its clone.
    cloneIndices = clone_labels(geno)
    clones = np.unique(cloneIndices)

    nTrain = int(np.round(TRAIN_SPLIT * len(clones)))

    for randomSeed in range(1, N_REPS + 1):
        np.random.seed(randomSeed)
        theseClones = np.random.choice(clones, len(clones), replace=False)
        trainClones, testClones = theseClones[:nTrain], theseClones[nTrain:]

        trainKey = np.where(np.isin(cloneIndices, trainClones), cloneIndices, -1)
        testKey = np.where(np.isin(cloneIndices, testClones), cloneIndices, -1)

        np.savetxt(os.path.join(KEYS_DIR, f"{randomSeed}_trainKey.csv"), trainKey, delimiter=",")
        np.savetxt(os.path.join(KEYS_DIR, f"{randomSeed}_testKey.csv"), testKey, delimiter=",")
        print(f"Seed {randomSeed}: {len(trainClones)} train clones, {len(testClones)} test clones")


if __name__ == "__main__":
    main()
