"""
Step 10 (image experiment) driver: end-to-end prediction accuracy of the image traits.

Port of getCorrelations.ipynb. For each seed (1..50):
  1. Decode the rrBLUP-predicted embedding of every test clone with that seed's VAE (05).
  2. Extract LWR, shape index, colour and redness from the decoded images (conventions from 09).
  3. Compare the test-clone accuracy of these end-to-end traits with the conventional rrBLUP
     trait predictions from 04.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10 -> 11
Requires: Shared/keys, Shared/fullPhenotypes.csv (03),
          Image experiment/predicted_traits/{seed}_rrBLUPpredictedTraits.csv (04),
          end-to-end/vae_checkpoints/{seed}_vae_16.pth (05),
          end-to-end/predicted_embeddings/{seed}_rrBLUPpredictedEmbeddings_16.csv (07).
Output: end-to-end/endToEndTraitCorrelations.csv (columns: seed, trait, method, test_r2)
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import torch

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(EXPERIMENT_DIR))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(EXPERIMENT_DIR)), "Shared"))
from data_utils import PHENOTYPES_PATH, load_keys  # noqa: E402  (shared data in Shared/)
from image_utils import TRAIT_DIR, end_to_end_traits, to_bgr  # noqa: E402  (image paths and helpers)

EMBEDDING_DIR = os.path.join(EXPERIMENT_DIR, "predicted_embeddings")
CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "vae_checkpoints")
OUTPUT_PATH = os.path.join(EXPERIMENT_DIR, "endToEndTraitCorrelations.csv")

EMBEDDING_SIZE = 16
SEEDS = range(1, 51)
TRAITS = ["LWR", "B", "G", "R", "Redness"]


def load_module(module_name, filename):
    """Import a numbered pipeline script, as 06_export_vae_embeddings.py does."""
    spec = importlib.util.spec_from_file_location(
        module_name, os.path.join(EXPERIMENT_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decode_embeddings(model, embeddings):
    """Decode latent vectors to flat images (3 x 100 x 100 per row) with the VAE decoder."""
    with torch.no_grad():
        return model.decode(torch.as_tensor(embeddings, dtype=torch.float32)).numpy()


def seed_correlations(seed, model, phenotypes):
    """Test-clone r2 of the conventional and end-to-end predictions for every trait, one seed."""
    _, test_mask, accession = load_keys(seed)
    test_clones = np.unique(accession[test_mask])

    # Known traits: clone means of the image phenotypes (take_mean in the notebook)
    known = phenotypes.groupby(accession).mean().loc[test_clones]
    conventional = pd.read_csv(os.path.join(TRAIT_DIR, f"{seed}_rrBLUPpredictedTraits.csv")).iloc[test_clones]

    # Predicted embeddings have one row per clone; only the test clones are decoded and scored
    embeddings = pd.read_csv(
        os.path.join(EMBEDDING_DIR, f"{seed}_rrBLUPpredictedEmbeddings_{EMBEDDING_SIZE}.csv")).to_numpy()
    decoded = decode_embeddings(model, embeddings[test_clones])
    end_to_end = pd.DataFrame([end_to_end_traits(to_bgr(image)) for image in decoded])

    rows = []
    for trait in TRAITS:
        truth = known[trait].to_numpy()
        predictions = {
            "conventional": conventional[trait].to_numpy(),
            "end-to-end": end_to_end[trait].to_numpy(),
        }
        for method, predicted in predictions.items():
            rows.append({"seed": seed, "trait": trait, "method": method,
                         "test_r2": np.corrcoef(predicted, truth)[0, 1] ** 2})
    return rows


def main():
    vae_script = load_module("train_vae", "05_train_vae.py")
    phenotypes = pd.read_csv(PHENOTYPES_PATH)[TRAITS]

    rows = []
    for seed in SEEDS:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{seed}_vae_{EMBEDDING_SIZE}.pth")
        embedding_path = os.path.join(EMBEDDING_DIR, f"{seed}_rrBLUPpredictedEmbeddings_{EMBEDDING_SIZE}.csv")
        if not (os.path.exists(checkpoint_path) and os.path.exists(embedding_path)):
            print(f"seed {seed}: missing checkpoint or predicted embeddings, skipping")
            continue

        model = vae_script.VAE()
        model.load_state_dict(torch.load(checkpoint_path, map_location=torch.device("cpu")))
        model.eval()

        seed_rows = seed_correlations(seed, model, phenotypes)
        rows.extend(seed_rows)
        print(f"seed {seed}: " + ", ".join(
            f"{r['trait']} {r['method']} {r['test_r2']:.3f}" for r in seed_rows))

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_PATH, index=False)
    print("\nTest r2 (mean and std over seeds):")
    print(results.groupby(["trait", "method"])["test_r2"].agg(["mean", "std"]).round(3).to_string())
    print(f"\nWrote {OUTPUT_PATH} with shape {results.shape}")


if __name__ == "__main__":
    main()
