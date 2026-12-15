"""
Step 4 (image experiment) driver: runs rrBLUPextractedTraitPredictor.R with Rscript.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08
Requires: R with rrBLUP, data.table, magrittr, dplyr, readr, reticulate installed.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(EXPERIMENT_DIR), "Shared"))
from data_utils import SHARED_DIR, require_geno, unique_individual_genotypes  # noqa: E402
R_SCRIPT = os.path.join(EXPERIMENT_DIR, "rrBLUPextractedTraitPredictor.R")


def main():
    geno = torch.load(require_geno(), map_location=torch.device("cpu")).type(torch.float32).numpy()
    individuals = unique_individual_genotypes(geno)

    # R reads these unique individuals as a raw float32 matrix and passes them to A.mat()
    with tempfile.TemporaryDirectory() as tmp_dir:
        geno_bin = os.path.join(tmp_dir, "unique_geno_float32.bin")
        individuals.astype(np.float32).tofile(geno_bin)

        env = dict(
            os.environ,
            # R (BLAS) and PyTorch each bundle libomp; allow both in one process
            KMP_DUPLICATE_LIB_OK="TRUE",
            EXPERIMENT_DIR=EXPERIMENT_DIR,
            SHARED_DIR=SHARED_DIR,
            GENO_BIN=geno_bin,
            GENO_NROW=str(individuals.shape[0]),
            GENO_NCOL=str(individuals.shape[1]),
        )
        subprocess.run(["Rscript", R_SCRIPT], cwd=EXPERIMENT_DIR, env=env, check=True)


if __name__ == "__main__":
    main()
