"""
Step 7 (text experiment): rrBLUP prediction of the raw character codes of each description.

Port of predictingRawTextFeatures.ipynb (code cells 3-4). Each of the 40 character-code positions
is predicted from genotypes with the seed's train/test split.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09
Requires: Text experiment/rawTextFeatures.csv (step 03), Shared/keys, Shared/fullGeno.pt
Output:   Text experiment/predicted_raw/{seed}_rrBLUPpredictedRawFeatures.csv for seeds 1-50,
          Text experiment/rrBLUPRawFeaturesCorrelations.csv
"""
import os
import sys

TEXT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TEXT_DIR)
from text_utils import RAW_DIR, RAW_TEXT_FEATURES_PATH, run_rrblup  # noqa: E402

CORRELATIONS_PATH = os.path.join(TEXT_DIR, "rrBLUPRawFeaturesCorrelations.csv")


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    run_rrblup(input_csv=RAW_TEXT_FEATURES_PATH, has_header=False, columns=None,
               output_dir=RAW_DIR, output_name="rrBLUPpredictedRawFeatures",
               correlations_path=CORRELATIONS_PATH)
    print(f"Wrote predictions to {RAW_DIR} and correlations to {CORRELATIONS_PATH}")


if __name__ == "__main__":
    main()
