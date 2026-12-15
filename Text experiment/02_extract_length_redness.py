"""
Step 2 (text experiment): extract length and redness numbers from each AI description.

Port of the extraction cells of numericToText.ipynb and predictingRawTextFeatures. The chat model
reads the 3-4 word description from step 01 and returns numeric values, which are kept as the
text-derived traits used by steps 05 and 10.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10
Requires: OPENAI_API_KEY; Text experiment/textPhenotypes.csv (step 01)
Output:   Text experiment/textPhenotypes.csv, updated in place with Extracted_Length and Extracted_Redness
"""
import os
import sys

import pandas as pd

TEXT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TEXT_DIR)
from text_utils import TEXT_PHENOTYPES_PATH, extract_length_redness, get_openai_client  # noqa: E402


def main():
    phenotypes = pd.read_csv(TEXT_PHENOTYPES_PATH)
    client = get_openai_client()

    extracted = phenotypes["AI_Description"].apply(lambda text: extract_length_redness(client, text))
    phenotypes["Extracted_Length"] = [pair[0] for pair in extracted]
    phenotypes["Extracted_Redness"] = [pair[1] for pair in extracted]

    phenotypes.to_csv(TEXT_PHENOTYPES_PATH, index=False)
    n_missing = int(phenotypes[["Extracted_Length", "Extracted_Redness"]].isna().any(axis=1).sum())
    print(f"Wrote {TEXT_PHENOTYPES_PATH}: {n_missing} rows could not be parsed (NaN)")


if __name__ == "__main__":
    main()
