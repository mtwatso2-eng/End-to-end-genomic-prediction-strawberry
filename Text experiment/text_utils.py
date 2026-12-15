"""
Shared code for the text experiment.

The numbered text steps (01-10) import their paths, text helpers and the rrBLUP driver from this
file. Genotype, key and phenotype data shared with the image experiment live in Shared/data_utils.py.
Text-experiment data that stays in this folder: textPhenotypes.csv, rawTextFeatures.csv and
embeddings.csv, plus the rrBLUP outputs (predicted_traits/, predicted_embeddings/, predicted_raw/).
"""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch

TEXT_DIR = os.path.dirname(os.path.abspath(__file__))
SHARED_DIR = os.path.join(os.path.dirname(TEXT_DIR), "Shared")
sys.path.insert(0, SHARED_DIR)
from data_utils import load_keys, require_geno, unique_individual_genotypes  # noqa: E402  (shared data in Shared/)

TEXT_PHENOTYPES_PATH = os.path.join(TEXT_DIR, "textPhenotypes.csv")
RAW_TEXT_FEATURES_PATH = os.path.join(TEXT_DIR, "rawTextFeatures.csv")
EMBEDDINGS_PATH = os.path.join(TEXT_DIR, "embeddings.csv")
TRAIT_DIR = os.path.join(TEXT_DIR, "predicted_traits")
EMBEDDING_DIR = os.path.join(TEXT_DIR, "predicted_embeddings")
RAW_DIR = os.path.join(TEXT_DIR, "predicted_raw")
DECODED_DIR = os.path.join(TEXT_DIR, "decoded_text")
FIGURE_DIR = os.path.join(TEXT_DIR, "figures")
R_SCRIPT = os.path.join(TEXT_DIR, "rrBLUPTextPredictor.R")
OPENAI_KEY_PATH = os.path.join(SHARED_DIR, "OpenAI_key.txt")

N_SEEDS = 50
EXTRACTED_TRAITS = ["Extracted_Length", "Extracted_Redness"]
RAW_TEXT_LENGTH = 40
EMBEDDING_MODEL = "text-embedding-ada-002"
CHAT_MODEL = "gpt-4o-mini"
EMBEDDING_BATCH_SIZE = 128

# Prompts from numericToText.ipynb (description) and numericToText.ipynb (extraction).
DESCRIPTION_PROMPT = (
    "Based on the provided phenotype data, describe the strawberry in 3-4 words. For reference, an LWR "
    "of 1 is short and LWR of 1.5 is long, and a redness of 80 is pale, a redness of 130 is light red, "
    "and a redness of 180 is deep red. R ranges from ~30 to ~100, G ranges from ~50 to ~140, B ranges "
    "from ~140 to ~240, and all three are inversely correlated with Redness."
)
EXTRACTION_PROMPT = (
    "Based on the provided phenotype description, generate numeric values for length and redness. "
    "Length should range from 0 (short) to 1 (long), and redness should range from 0 (not red) to 1 (red). "
    "Your response should be strictly of the form 'Length: __, Redness: __'"
)


def clone_original_text(sentences, seed):
    """Original description of every clone for one seed, in clone-index order (first image of each clone)."""
    _, _, accession = load_keys(seed)
    _, first_rows = np.unique(accession, return_index=True)
    return [sentences[i] for i in first_rows]


def load_openai_key():
    """OpenAI API key: OPENAI_API_KEY if set, otherwise Shared/OpenAI_key.txt (git-ignored)."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key and os.path.exists(OPENAI_KEY_PATH):
        with open(OPENAI_KEY_PATH, encoding="utf-8") as f:
            api_key = f.read().strip()
    if not api_key:
        raise RuntimeError(f"No OpenAI key found. Set OPENAI_API_KEY or create {OPENAI_KEY_PATH}.")
    return api_key


def get_openai_client():
    """OpenAI client using load_openai_key(). The key is never written into the code."""
    from openai import OpenAI
    return OpenAI(api_key=load_openai_key())


def describe_phenotypes(row):
    """Phenotype text sent to the chat model, from one row of Shared/fullPhenotypes.csv."""
    return (f"LWR: {row['LWR']:.2f}, Blue: {row['B']:.2f}, Green: {row['G']:.2f}, "
            f"Red: {row['R']:.2f}, Redness: {row['Redness']:.2f}")


def text_to_codes(sentence):
    """Character codes of a description, zero-padded to RAW_TEXT_LENGTH (predictingRawTextFeatures)."""
    if len(sentence) > RAW_TEXT_LENGTH:
        raise ValueError(f"Description longer than {RAW_TEXT_LENGTH} characters: {sentence!r}")
    codes = np.array([ord(c) for c in sentence], dtype=float)
    return np.pad(codes, (0, RAW_TEXT_LENGTH - len(codes)), "constant")


def codes_to_text(vector):
    """Text from predicted (non-integer) character codes: round, then keep codes 1-255."""
    rounded = np.round(np.asarray(vector, dtype=float)).astype(int)
    return "".join(chr(x) for x in rounded if 0 < x < 256)


def parse_length_redness(reply):
    """Parse 'Length: __, Redness: __' into two floats. Unparseable parts become NaN."""
    values = []
    for part in str(reply).split(",")[:2]:
        cleaned = re.sub(r"[a-zA-Z:]", "", part).strip()
        try:
            values.append(float(cleaned))
        except ValueError:
            values.append(np.nan)
    values += [np.nan] * (2 - len(values))
    return values[0], values[1]


def extract_length_redness(client, description):
    """Chat-model estimate of (length, redness) for one text description."""
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": EXTRACTION_PROMPT},
                {"type": "text", "text": "Description: " + str(description)},
            ],
        }],
        temperature=0,
    )
    return parse_length_redness(response.choices[0].message.content)


def get_embeddings(client, texts):
    """Ada-002 embeddings of a list of texts, requested in batches of EMBEDDING_BATCH_SIZE."""
    outputs = []
    texts = list(texts)
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start:start + EMBEDDING_BATCH_SIZE]
        response = client.embeddings.create(input=batch, model=EMBEDDING_MODEL, encoding_format="float")
        outputs.extend(e.embedding for e in response.data)
    return np.array(outputs, dtype=np.float32)


def run_rrblup(input_csv, has_header, columns, output_dir, output_name, correlations_path, seeds=None):
    """rrBLUP prediction of a per-image table from genotypes, through rrBLUPTextPredictor.R.

    Writes output_dir/{seed}_{output_name}.csv (clone x trait predictions) and
    correlations_path (h2, train_r2 and test_r2 per trait and seed).
    columns=None predicts every column of the table.
    """
    seeds = list(seeds) if seeds is not None else list(range(1, N_SEEDS + 1))
    geno = torch.load(require_geno(), map_location=torch.device("cpu")).type(torch.float32).numpy()
    individuals = unique_individual_genotypes(geno)

    with tempfile.TemporaryDirectory() as tmp_dir:
        geno_bin = os.path.join(tmp_dir, "unique_geno_float32.bin")
        individuals.astype(np.float32).tofile(geno_bin)

        env = dict(
            os.environ,
            # R (BLAS) and PyTorch each bundle libomp; allow both in one process
            KMP_DUPLICATE_LIB_OK="TRUE",
            SHARED_DIR=SHARED_DIR,
            INPUT_CSV=input_csv,
            HAS_HEADER="TRUE" if has_header else "FALSE",
            COLUMNS=",".join(columns or []),
            OUTPUT_DIR=output_dir,
            OUTPUT_NAME=output_name,
            CORRELATIONS_PATH=correlations_path,
            SEEDS=",".join(str(s) for s in seeds),
            GENO_BIN=geno_bin,
            GENO_NROW=str(individuals.shape[0]),
            GENO_NCOL=str(individuals.shape[1]),
        )
        subprocess.run(["Rscript", R_SCRIPT], cwd=TEXT_DIR, env=env, check=True)

