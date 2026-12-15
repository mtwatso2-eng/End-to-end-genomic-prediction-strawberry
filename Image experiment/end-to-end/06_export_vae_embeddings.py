"""
Step 6 (image experiment): encode every image with a trained VAE and save the
latent means, one file per seed.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08
Input:  Image experiment/fullImages.pt
        end-to-end/vae_checkpoints/{seed}_vae_16.pth
Output: end-to-end/vae_embeddings/{seed}_embedding_16.pt, shape (13922, 16)

Uses the latent mean (mu), as in the notebook's VAE.ipynb embedding cell.
"""
import importlib.util
import os
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(EXPERIMENT_DIR))
from image_utils import require_images  # noqa: E402  (shared paths in Image experiment/)
CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "vae_checkpoints")
EMBEDDING_DIR = os.path.join(EXPERIMENT_DIR, "vae_embeddings")

SEEDS = range(1, 51)
BATCH_SIZE = 2**10
ENCODING_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_vae_class():
    """Reuse the VAE definition from 05_train_vae.py so the architecture stays in one place."""
    spec = importlib.util.spec_from_file_location(
        "train_vae", os.path.join(EXPERIMENT_DIR, "05_train_vae.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.VAE


def main():
    VAE = load_vae_class()
    images = torch.load(require_images(), map_location=torch.device("cpu")).type(torch.float32)
    loader = DataLoader(TensorDataset(images), batch_size=BATCH_SIZE, shuffle=False)
    os.makedirs(EMBEDDING_DIR, exist_ok=True)

    for seed in SEEDS:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{seed}_vae_{ENCODING_SIZE}.pth")
        if not os.path.exists(checkpoint_path):
            print(f"seed {seed}: no checkpoint, skipping")
            continue

        model = VAE().to(DEVICE)
        model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
        model.eval()

        means = []
        with torch.no_grad():
            for (batch,) in loader:
                flat = batch.view(batch.size(0), -1).to(DEVICE)
                mu, _ = model.encode(flat)
                means.append(mu.cpu())

        embeddings = torch.cat(means, dim=0)
        out_path = os.path.join(EMBEDDING_DIR, f"{seed}_embedding_{ENCODING_SIZE}.pt")
        torch.save(embeddings, out_path)
        print(f"seed {seed}: saved {tuple(embeddings.shape)} to {out_path}")


if __name__ == "__main__":
    main()
