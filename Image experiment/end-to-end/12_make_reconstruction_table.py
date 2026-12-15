"""
Step 12 (image experiment) driver: VAE reconstruction accuracy, as Table 1 of the manuscript.

For each seed (1..50):
  1. Encode every test image with that seed's VAE (latent mean, as in 06) and decode it.
  2. Pixel MSE between original and reconstructed test images, on the 0-255 scale (as VAE.ipynb).
  3. Squared Pearson correlation (r2) between original and reconstructed extracted traits
     (LWR, R, G, B, Redness), with the VAE.ipynb trait conventions from image_utils.py.
Then, across seeds, mean (sd) of each metric, written in the manuscript's Table 1 layout.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10 -> 11 -> 12
Requires: Shared/keys (02), Image experiment/fullImages.pt,
          end-to-end/vae_checkpoints/{seed}_vae_16.pth (05).
Set RECON_SEEDS (comma-separated, e.g. "1,2") to run a subset of seeds.
Outputs (in end-to-end/):
  reconstruction_metrics.csv       one row per seed
  table1_vae_reconstruction.csv    mean (sd) per metric, as Table 1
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
from data_utils import load_keys  # noqa: E402  (shared keys in Shared/)
from image_utils import require_images, reconstruction_traits, to_bgr  # noqa: E402  (image paths and helpers)

CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "vae_checkpoints")
METRICS_PATH = os.path.join(EXPERIMENT_DIR, "reconstruction_metrics.csv")
TABLE_PATH = os.path.join(EXPERIMENT_DIR, "table1_vae_reconstruction.csv")

EMBEDDING_SIZE = 16
N_SEEDS = 50
SEEDS = ([int(s) for s in os.environ["RECON_SEEDS"].split(",")]
         if "RECON_SEEDS" in os.environ else list(range(1, N_SEEDS + 1)))
TRAITS = ["LWR", "R", "G", "B", "Redness"]  # row order of manuscript Table 1


def load_module(module_name, filename):
    """Import a numbered pipeline script, as 06_export_vae_embeddings.py does."""
    spec = importlib.util.spec_from_file_location(
        module_name, os.path.join(EXPERIMENT_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def original_traits(images):
    """Extracted traits of every original image, computed once and reused for every seed."""
    return pd.DataFrame([reconstruction_traits(to_bgr(image)) for image in images])


def reconstruction_row(seed, model, images, known_all):
    """Test-image reconstruction MSE and trait r2 for one seed."""
    _, test_mask, _ = load_keys(seed)
    test_rows = np.where(test_mask)[0]
    originals = images[test_rows]

    with torch.no_grad():
        mu, _ = model.encode(torch.as_tensor(originals, dtype=torch.float32))
        reconstructed = np.clip(model.decode(mu).numpy(), 0, 1)

    # VAE.ipynb reports the MSE on the 0-255 scale, computed in float64 so uint8 subtraction cannot wrap
    mse_255 = [np.mean((to_bgr(o).astype(np.float64) - to_bgr(r).astype(np.float64)) ** 2)
               for o, r in zip(originals, reconstructed)]
    known = known_all.iloc[test_rows].reset_index(drop=True)
    predicted = pd.DataFrame([reconstruction_traits(to_bgr(r)) for r in reconstructed])

    row = {"seed": seed, "n_test_images": len(test_rows),
           "pixel_mse_0_1": float(np.mean((reconstructed - originals) ** 2)),
           "pixel_mse_0_255": float(np.mean(mse_255))}
    for trait in TRAITS:
        row[f"r2_{trait}"] = np.corrcoef(known[trait], predicted[trait])[0, 1] ** 2
    return row


def summary_table(metrics):
    """Table 1 layout: mean (sd) over seeds, one row for pixels and one per extracted trait."""
    def cell(column, fmt):
        return fmt.format(metrics[column].mean(), metrics[column].std())

    rows = [{"Trait": "Pixel", "MSE (sd)": cell("pixel_mse_0_255", "{:.1f} ({:.3f})"), "r2 (sd)": "–"}]
    for trait in TRAITS:
        rows.append({"Trait": trait, "MSE (sd)": "–", "r2 (sd)": cell(f"r2_{trait}", "{:.3f} ({:.3f})")})
    return pd.DataFrame(rows)


def main():
    vae_script = load_module("train_vae", "05_train_vae.py")
    images = torch.load(require_images(), map_location=torch.device("cpu")).type(torch.float32).numpy()
    images = images.reshape(images.shape[0], -1)
    known_all = original_traits(images)

    rows = []
    for seed in SEEDS:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{seed}_vae_{EMBEDDING_SIZE}.pth")
        if not os.path.exists(checkpoint_path):
            print(f"seed {seed}: no checkpoint, skipping")
            continue

        model = vae_script.VAE()
        model.load_state_dict(torch.load(checkpoint_path, map_location=torch.device("cpu")))
        model.eval()

        row = reconstruction_row(seed, model, images, known_all)
        rows.append(row)
        print(f"seed {seed}: MSE(0-255) {row['pixel_mse_0_255']:.2f}, " + ", ".join(
            f"r2 {t} {row[f'r2_{t}']:.3f}" for t in TRAITS))

    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS_PATH, index=False)
    table = summary_table(metrics)
    table.to_csv(TABLE_PATH, index=False)
    print(f"\nTable 1 (mean (sd) over {len(metrics)} seeds):")
    print(table.to_string(index=False))
    print(f"\nWrote {METRICS_PATH} and {TABLE_PATH}")


if __name__ == "__main__":
    main()
