"""
Step 3 (text experiment): convert each AI description to raw character codes.

Port of predictingRawTextFeatures.ipynb (code cell 1). Each description becomes a row of
40 character codes, zero-padded, which step 07 predicts with rrBLUP.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10
Requires: Text experiment/textPhenotypes.csv (step 01)
Output:   Text experiment/rawTextFeatures.csv (one row per image, 40 columns, no header)
"""
import os
import sys

import numpy as np
import pandas as pd

TEXT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TEXT_DIR)
from text_utils import RAW_TEXT_FEATURES_PATH, RAW_TEXT_LENGTH, TEXT_PHENOTYPES_PATH, text_to_codes  # noqa: E402


def main():
    sentences = pd.read_csv(TEXT_PHENOTYPES_PATH, header=0)["AI_Description"].astype(str).tolist()
    # Descriptions longer than RAW_TEXT_LENGTH are truncated to fit, and each one is reported
    fitted = []
    for i, sentence in enumerate(sentences):
        if len(sentence) > RAW_TEXT_LENGTH:
            print(f"row {i}: truncated {len(sentence)} -> {RAW_TEXT_LENGTH} characters: {sentence!r}")
            sentence = sentence[:RAW_TEXT_LENGTH]
        fitted.append(sentence)
    raw_features = np.array([text_to_codes(sentence) for sentence in fitted])
    np.savetxt(RAW_TEXT_FEATURES_PATH, raw_features, delimiter=",")
    print(f"Wrote {RAW_TEXT_FEATURES_PATH} with shape {raw_features.shape}")


if __name__ == "__main__":
    main()
