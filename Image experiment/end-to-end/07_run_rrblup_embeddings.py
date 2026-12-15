"""
Step 7 (image experiment) driver: rrBLUP prediction of VAE embeddings from genotypes.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08
Requires: step 06 outputs in vae_embeddings/ as CSV (written here from the .pt files).
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(EXPERIMENT_DIR)), "Shared"))
from data_utils import SHARED_DIR, require_geno, unique_individual_genotypes  # noqa: E402  (shared data)
EMBEDDING_DIR = os.path.join(EXPERIMENT_DIR, "vae_embeddings")
R_SCRIPT = os.path.join(EXPERIMENT_DIR, "rrBLUPembeddingPredictor.R")
EMBEDDING_SIZE = 16


def export_embedding_csvs():
    """R reads embeddings as CSV, so write each seed's .pt file to a matching CSV.

    Always rewrites the CSV from the .pt file. An existing CSV may come from an earlier VAE run,
    and skipping it would silently fit the rrBLUP models to the wrong embedding space.
    """
    for name in sorted(os.listdir(EMBEDDING_DIR)):
        if not name.endswith(f"_embedding_{EMBEDDING_SIZE}.pt"):
            continue
        csv_path = os.path.join(EMBEDDING_DIR, name[:-3] + ".csv")
        embeddings = torch.load(os.path.join(EMBEDDING_DIR, name), map_location="cpu").numpy()
        np.savetxt(csv_path, embeddings, delimiter=",")


def main():
    export_embedding_csvs()

    geno = torch.load(require_geno(), map_location=torch.device("cpu")).type(torch.float32).numpy()
    individuals = unique_individual_genotypes(geno)

    with tempfile.TemporaryDirectory() as tmp_dir:
        geno_bin = os.path.join(tmp_dir, "unique_geno_float32.bin")
        individuals.astype(np.float32).tofile(geno_bin)

        env = dict(
            os.environ,
            KMP_DUPLICATE_LIB_OK="TRUE",
            EXPERIMENT_DIR=EXPERIMENT_DIR,
            SHARED_DIR=SHARED_DIR,
            EMBEDDING_SIZE=str(EMBEDDING_SIZE),
            GENO_BIN=geno_bin,
            GENO_NROW=str(individuals.shape[0]),
            GENO_NCOL=str(individuals.shape[1]),
        )
        subprocess.run(["Rscript", R_SCRIPT], cwd=EXPERIMENT_DIR, env=env, check=True)


if __name__ == "__main__":
    main()
