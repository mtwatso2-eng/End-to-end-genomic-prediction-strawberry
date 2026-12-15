"""
Step 4 (text experiment): ada-002 embeddings of each AI description.

Port of the embedding cell of textToEmbedding.ipynb (code cell 3). Embeddings are the
input to rrBLUP in step 06 and to the vec2text decoder in step 08.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10
Requires: OPENAI_API_KEY; Text experiment/textPhenotypes.csv (step 01)
Output:   Text experiment/embeddings.csv (one row per image, 1536 columns, no header)
"""
import os
import sys

import pandas as pd

TEXT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TEXT_DIR)
from text_utils import EMBEDDINGS_PATH, TEXT_PHENOTYPES_PATH, get_embeddings, get_openai_client  # noqa: E402


def main():
    sentences = pd.read_csv(TEXT_PHENOTYPES_PATH, header=0)["AI_Description"].astype(str).tolist()
    embeddings = get_embeddings(get_openai_client(), sentences)
    pd.DataFrame(embeddings).to_csv(EMBEDDINGS_PATH, index=False, header=False)
    print(f"Wrote {EMBEDDINGS_PATH} with shape {embeddings.shape}")


if __name__ == "__main__":
    main()
