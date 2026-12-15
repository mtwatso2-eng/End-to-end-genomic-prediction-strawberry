"""
Step 8 (text experiment): decode rrBLUP-predicted embeddings back to text with vec2text.

Port of the decoding cell of textToEmbedding.ipynb (code cell 6). For each seed, each clone's
predicted embedding (step 06) is inverted to text. The notebook stopped after seed 1 (a `break`);
this port runs every seed.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10
Requires: vec2text (pip install vec2text), torch with a CUDA GPU for practical speed,
          Text experiment/predicted_embeddings/{seed}_rrBLUPpredictedEmbeddings.csv (step 06),
          Text experiment/textPhenotypes.csv (step 01), Shared/keys
Output:   Text experiment/decoded_text/{seed}_rrBLUPpredictedText.csv (columns: original, predicted)
"""
import os
import sys

import pandas as pd
import torch

TEXT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TEXT_DIR)
from text_utils import (DECODED_DIR, EMBEDDING_DIR, N_SEEDS, TEXT_PHENOTYPES_PATH,  # noqa: E402
                        clone_original_text)

DECODE_BATCH_SIZE = 100
N_CLONES = 563
NUM_STEPS = 5
SEQUENCE_BEAM_WIDTH = 2
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")  # Apple GPU
else:
    DEVICE = torch.device("cpu")


def decode_batches(corrector, embeddings):
    """vec2text inversion of an N x 1536 tensor, in batches of DECODE_BATCH_SIZE."""
    import vec2text

    decoded = []
    for start in range(0, len(embeddings), DECODE_BATCH_SIZE):
        batch = embeddings[start:start + DECODE_BATCH_SIZE].to(DEVICE)
        decoded.extend(vec2text.invert_embeddings(
            embeddings=batch, corrector=corrector,
            num_steps=NUM_STEPS, sequence_beam_width=SEQUENCE_BEAM_WIDTH))
    return decoded


def main():
    import vec2text

    os.makedirs(DECODED_DIR, exist_ok=True)
    sentences = pd.read_csv(TEXT_PHENOTYPES_PATH, header=0)["AI_Description"].astype(str).tolist()
    corrector = vec2text.load_pretrained_corrector("text-embedding-ada-002")

    for seed in range(1, N_SEEDS + 1):
        print(f"seed {seed}")
        predicted_df = pd.read_csv(os.path.join(EMBEDDING_DIR, f"{seed}_rrBLUPpredictedEmbeddings.csv"))
        predicted = torch.tensor(predicted_df.to_numpy()).type(torch.float32)[:N_CLONES]
        predicted_text = decode_batches(corrector, predicted)

        originals = clone_original_text(sentences, seed)[:N_CLONES]
        out = pd.DataFrame({"original": originals, "predicted": predicted_text[:len(originals)]})
        out.to_csv(os.path.join(DECODED_DIR, f"{seed}_rrBLUPpredictedText.csv"), index=False)
    print(f"Wrote decoded text for {N_SEEDS} seeds to {DECODED_DIR}")


if __name__ == "__main__":
    main()
