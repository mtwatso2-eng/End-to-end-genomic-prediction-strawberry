"""
Step 9 (text experiment): end-to-end prediction accuracy of the text pipeline.

Port of the end-to-end cells of numericToText.ipynb (code cells 14-16) and plotCorrelations.ipynb.
For each seed (1..50):
  1. Read the decoded text of every test clone (step 08, column "predicted").
  2. Ask the chat model for length and redness from that text (the same prompt as step 02).
  3. Compare the r2 with the clone means of the known extracted traits (Extracted_Length and
     Extracted_Redness in textPhenotypes.csv). A shuffled-phenotype control is scored too.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10
Requires: OPENAI_API_KEY; Text experiment/decoded_text/{seed}_rrBLUPpredictedText.csv (step 08),
          Text experiment/textPhenotypes.csv (step 02), Shared/keys
Output:   Text experiment/endToEndTextCorrelations.csv (columns: Random_Seed, Type, Extracted_Length,
          Extracted_Redness). Type is Original or Shuffled.
Note:     one chat-model call per test clone per seed, so a full run makes many API requests.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

TEXT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TEXT_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(TEXT_DIR), "Shared"))
from data_utils import load_keys  # noqa: E402  (shared keys in Shared/)
from text_utils import (DECODED_DIR, EXTRACTED_TRAITS, N_SEEDS, TEXT_PHENOTYPES_PATH,  # noqa: E402
                        clone_original_text, extract_length_redness, get_openai_client)

CORRELATIONS_PATH = os.path.join(TEXT_DIR, "endToEndTextCorrelations.csv")
N_CLONES = 563


def clone_means(values, accession):
    """Mean of every column over each clone (accession), in clone-index order."""
    return pd.DataFrame(values).groupby(accession).mean()


def seed_rows(client, seed, known_clone_means):
    """Original and shuffled r2 of the end-to-end predictions for one seed."""
    _, test_mask, accession = load_keys(seed)
    test_clones = np.unique(accession[test_mask])

    decoded = pd.read_csv(os.path.join(DECODED_DIR, f"{seed}_rrBLUPpredictedText.csv"))
    decoded_text = decoded["predicted"].astype(str).tolist()[:N_CLONES]

    # Predicted traits from decoded text, one row per test clone (0-based clone order in the file)
    predicted = pd.DataFrame(
        [extract_length_redness(client, decoded_text[clone]) for clone in test_clones],
        columns=EXTRACTED_TRAITS)
    truth = known_clone_means.loc[test_clones, EXTRACTED_TRAITS].reset_index(drop=True)

    original = {"Random_Seed": seed, "Type": "Original"}
    shuffled_truth = truth.sample(frac=1, random_state=seed).reset_index(drop=True)
    shuffled = {"Random_Seed": seed, "Type": "Shuffled"}
    for col in EXTRACTED_TRAITS:
        ok = predicted[col].notna()
        original[col] = pearsonr(predicted[col][ok], truth[col][ok]).statistic ** 2
        shuffled[col] = pearsonr(predicted[col][ok], shuffled_truth[col][ok]).statistic ** 2
    return [original, shuffled]


def main():
    client = get_openai_client()
    phenotypes = pd.read_csv(TEXT_PHENOTYPES_PATH)[EXTRACTED_TRAITS]

    # SCORE_SEEDS (comma-separated) scores a subset, e.g. while step 08 is still decoding; default: all seeds
    seeds = ([int(s) for s in os.environ["SCORE_SEEDS"].split(",")]
             if "SCORE_SEEDS" in os.environ else list(range(1, N_SEEDS + 1)))
    rows = []
    for seed in seeds:
        _, _, accession = load_keys(seed)
        known = clone_means(phenotypes.to_numpy(), accession)
        known.columns = EXTRACTED_TRAITS
        rows.extend(seed_rows(client, seed, known))
        print(f"seed {seed} done")

    results = pd.DataFrame(rows)
    results.to_csv(CORRELATIONS_PATH, index=False)
    print(results.groupby("Type")[EXTRACTED_TRAITS].agg(["mean", "std"]).round(3).to_string())
    print(f"Wrote {CORRELATIONS_PATH} with shape {results.shape}")


if __name__ == "__main__":
    main()
