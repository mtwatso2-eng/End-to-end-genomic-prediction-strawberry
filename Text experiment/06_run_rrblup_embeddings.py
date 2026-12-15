"""
Step 6 (text experiment): rrBLUP prediction of the ada-002 description embeddings.

Port of genoToEmbedding.ipynb (code cell 3). Each of the 1536 embedding components is predicted
from genotypes with the seed's train/test split.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09
Requires: Text experiment/embeddings.csv (step 04), Shared/keys, Shared/fullGeno.pt
Output:   Text experiment/predicted_embeddings/{seed}_rrBLUPpredictedEmbeddings.csv for seeds 1-50,
          Text experiment/rrBLUPembeddingCorrelations.csv
"""
import os
import sys

TEXT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TEXT_DIR)
from text_utils import EMBEDDING_DIR, EMBEDDINGS_PATH, run_rrblup  # noqa: E402

CORRELATIONS_PATH = os.path.join(TEXT_DIR, "rrBLUPembeddingCorrelations.csv")


def main():
    os.makedirs(EMBEDDING_DIR, exist_ok=True)
    run_rrblup(input_csv=EMBEDDINGS_PATH, has_header=False, columns=None,
               output_dir=EMBEDDING_DIR, output_name="rrBLUPpredictedEmbeddings",
               correlations_path=CORRELATIONS_PATH)
    print(f"Wrote predictions to {EMBEDDING_DIR} and correlations to {CORRELATIONS_PATH}")


if __name__ == "__main__":
    main()
