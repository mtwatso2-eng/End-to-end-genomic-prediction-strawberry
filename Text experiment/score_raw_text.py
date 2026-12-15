"""
Step 14 (text experiment): end-to-end scoring of the rrBLUP-predicted raw character codes.

Port of the end-to-end scoring in 09_get_text_correlations.py, with raw character codes as the
source of the text instead of vec2text. For each seed:
  1. Read the predicted raw character codes of every clone (predicted_raw/{seed}_rrBLUPpredictedRawFeatures.csv,
     one row per clone in clone-index order, from step 07).
  2. For each test clone, convert its codes to text with codes_to_text (no model call).
  3. Ask the chat model for length and redness from that text (the same prompt as step 02).
  4. Compare with the clone means of the known extracted traits, plus a shuffled-phenotype control.

Run one seed per process, e.g. SCORE_SEEDS=3 python score_raw_text.py, so seeds can run in parallel.
Then run `python score_raw_text.py --merge` to write rawEndToEndCorrelations.csv from the per-seed files.

Requires: OPENAI_API_KEY (or Shared/OpenAI_key.txt); predicted_raw/{seed}_rrBLUPpredictedRawFeatures.csv (step 07),
          textPhenotypes.csv (step 01), Shared/keys
Output:   raw_scores/{seed}_rawEndToEnd.csv (columns: Random_Seed, Type, Extracted_Length, Extracted_Redness)
          raw_scores/{seed}_decoded.csv (clone, decoded text, predicted length and redness)
          rawEndToEndCorrelations.csv (all seeds merged, same columns as endToEndTextCorrelations.csv)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

TEXT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TEXT_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(TEXT_DIR), "Shared"))
from data_utils import load_keys  # noqa: E402  (shared keys in Shared/)
from text_utils import (EXTRACTED_TRAITS, N_SEEDS, TEXT_PHENOTYPES_PATH,  # noqa: E402
                        codes_to_text, extract_length_redness, get_openai_client)

RAW_PRED_DIR = os.path.join(TEXT_DIR, "predicted_raw")
OUT_DIR = os.path.join(TEXT_DIR, "raw_scores")
MERGED_PATH = os.path.join(TEXT_DIR, "rawEndToEndCorrelations.csv")
N_CLONES = 563


def safe_r2(x, y):
    """Squared Pearson correlation, or NaN when fewer than 3 usable pairs or a constant input."""
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return pearsonr(x[ok], y[ok]).statistic ** 2


def score_seed(client, seed, phenotypes):
    """Original and shuffled r2 of the raw-code end-to-end predictions for one seed, and the decoded text."""
    _, test_mask, accession = load_keys(seed)
    test_clones = np.unique(accession[test_mask])

    known = pd.DataFrame(phenotypes.to_numpy(), columns=EXTRACTED_TRAITS).groupby(accession).mean()
    truth = known.loc[test_clones, EXTRACTED_TRAITS].reset_index(drop=True)

    codes = pd.read_csv(os.path.join(RAW_PRED_DIR, f"{seed}_rrBLUPpredictedRawFeatures.csv")).to_numpy(dtype=float)
    assert codes.shape[0] == N_CLONES, f"expected {N_CLONES} clone rows, got {codes.shape[0]}"
    texts = [codes_to_text(codes[clone]) for clone in test_clones]

    replies = [extract_length_redness(client, text) for text in texts]
    predicted = pd.DataFrame(replies, columns=EXTRACTED_TRAITS)

    shuffled_truth = truth.sample(frac=1, random_state=seed).reset_index(drop=True)
    original = {"Random_Seed": seed, "Type": "Original"}
    shuffled = {"Random_Seed": seed, "Type": "Shuffled"}
    for col in EXTRACTED_TRAITS:
        original[col] = safe_r2(predicted[col].to_numpy(dtype=float), truth[col].to_numpy(dtype=float))
        shuffled[col] = safe_r2(predicted[col].to_numpy(dtype=float), shuffled_truth[col].to_numpy(dtype=float))

    decoded = pd.DataFrame({"clone": test_clones, "decoded_text": texts,
                            "predicted_length": predicted[EXTRACTED_TRAITS[0]],
                            "predicted_redness": predicted[EXTRACTED_TRAITS[1]]})
    return [original, shuffled], decoded


def merge():
    """Combine the per-seed files into rawEndToEndCorrelations.csv, ordered by seed."""
    files = sorted(glob.glob(os.path.join(OUT_DIR, "*_rawEndToEnd.csv")),
                   key=lambda p: int(os.path.basename(p).split("_")[0]))
    merged = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    merged.to_csv(MERGED_PATH, index=False)
    print(f"Merged {len(files)} seeds into {MERGED_PATH} with shape {merged.shape}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--merge":
        merge()
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    client = get_openai_client()
    phenotypes = pd.read_csv(TEXT_PHENOTYPES_PATH)[EXTRACTED_TRAITS]
    seeds = ([int(s) for s in os.environ["SCORE_SEEDS"].split(",")]
             if "SCORE_SEEDS" in os.environ else list(range(1, N_SEEDS + 1)))
    for seed in seeds:
        rows, decoded = score_seed(client, seed, phenotypes)
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, f"{seed}_rawEndToEnd.csv"), index=False)
        decoded.to_csv(os.path.join(OUT_DIR, f"{seed}_decoded.csv"), index=False)
        print(f"seed {seed} done: Length {rows[0][EXTRACTED_TRAITS[0]]:.4f}, "
              f"Redness {rows[0][EXTRACTED_TRAITS[1]]:.4f}")


if __name__ == "__main__":
    main()
