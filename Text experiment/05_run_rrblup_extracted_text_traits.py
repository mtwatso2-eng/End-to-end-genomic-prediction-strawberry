"""
Step 5 (text experiment): rrBLUP prediction of the text-extracted length and redness.

Port of rrBLUPextractedTraitPredictor.ipynb. The genomic prediction uses the clone means of
Extracted_Length and Extracted_Redness from step 02, with the seed's train/test split.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09
Requires: Text experiment/textPhenotypes.csv (step 02), Shared/keys, Shared/fullGeno.pt
Output:   Text experiment/predicted_traits/{seed}_rrBLUPpredictedTraits.csv for seeds 1-50,
          Text experiment/rrBLUPextractedTraitCorrelations.csv
"""
import os
import sys

import pandas as pd

TEXT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TEXT_DIR)
from text_utils import (EXTRACTED_TRAITS, TEXT_PHENOTYPES_PATH, TRAIT_DIR,  # noqa: E402
                        run_rrblup)

CORRELATIONS_PATH = os.path.join(TEXT_DIR, "rrBLUPextractedTraitCorrelations.csv")


def main():
    os.makedirs(TRAIT_DIR, exist_ok=True)
    # Only the two extracted traits are predicted (the notebook's traits list); R selects these columns
    run_rrblup(input_csv=TEXT_PHENOTYPES_PATH, has_header=True, columns=EXTRACTED_TRAITS,
               output_dir=TRAIT_DIR, output_name="rrBLUPpredictedTraits",
               correlations_path=CORRELATIONS_PATH)
    print(f"Wrote predictions to {TRAIT_DIR} and correlations to {CORRELATIONS_PATH}")


if __name__ == "__main__":
    main()
