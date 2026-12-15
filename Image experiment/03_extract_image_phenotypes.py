"""
Step 3 (image experiment): extract phenotypes from the original strawberry images.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08
Input:  Image experiment/fullImages.pt
Output: Shared/fullPhenotypes.csv (columns: LWR, B, G, R, Redness)
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(EXPERIMENT_DIR), "Shared"))
from data_utils import PHENOTYPES_PATH as OUTPUT_PATH  # noqa: E402  (shared data in Shared/)
sys.path.insert(0, EXPERIMENT_DIR)
from image_utils import require_images, reconstruction_traits, to_bgr  # noqa: E402  (shared helpers)


def main():
    images = torch.load(require_images(), map_location=torch.device("cpu")).type(torch.float32)

    # Images are stored in BGR order (cv2.imread in preprocessImages.ipynb); reconstruction_traits
    # converts to RGB before taking colour means, the same as every other step.
    traits = pd.DataFrame([reconstruction_traits(to_bgr(image.numpy().reshape(-1))) for image in images])
    phenotypes = traits[["LWR", "B", "G", "R", "Redness"]]
    phenotypes.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {OUTPUT_PATH} with shape {phenotypes.shape}")


if __name__ == "__main__":
    main()
