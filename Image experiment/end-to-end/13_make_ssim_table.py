"""
Step 13 (image experiment): structural similarity (SSIM) of VAE and PCA reconstructions.

For each seed (1..50), the VAE and the 16-component PCA reconstruct the same test images. Each
reconstruction is scored against the original image with SSIM, and the table reports the mean (sd)
over seeds for each method and the paired difference (VAE minus PCA).

SSIM follows Wang et al. (2004): luminance, contrast and structure terms in a sliding window,
computed on the 0-255 scale for each RGB channel, with C1 = (0.01 * 255)^2, C2 = (0.03 * 255)^2 and
a 7 x 7 uniform window. The score for an image is the mean over channels and window positions, and
the reported value is the mean over test images. Implemented in numpy and scipy, with no new dependency.

Inputs:  Shared/keys, Image experiment/fullImages.pt,
         end-to-end/vae_checkpoints/{seed}_vae_16.pth, PCA/components/{seed}_components.npz
Outputs: end-to-end/ssim_metrics.csv   one row per seed
         end-to-end/ssim_table.csv     mean (sd) per method, and the paired difference
Set SSIM_SEEDS (comma-separated, e.g. "1,2") to run a subset.
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import uniform_filter

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.dirname(EXPERIMENT_DIR)
PCA_DIR = os.path.join(IMAGE_DIR, "PCA")
sys.path.insert(0, IMAGE_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(IMAGE_DIR), "Shared"))
from data_utils import load_keys  # noqa: E402
from image_utils import require_images, to_bgr  # noqa: E402

CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "vae_checkpoints")
COMPONENT_DIR = os.path.join(PCA_DIR, "components")
METRICS_PATH = os.path.join(EXPERIMENT_DIR, "ssim_metrics.csv")
TABLE_PATH = os.path.join(EXPERIMENT_DIR, "ssim_table.csv")



def load_vae_module():
    """Import the VAE class from 05_train_vae.py, as 12_make_reconstruction_table.py does."""
    spec = importlib.util.spec_from_file_location(
        "train_vae", os.path.join(EXPERIMENT_DIR, "05_train_vae.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ssim_image(x, y):
    """Mean SSIM of two H x W x C images on the 0-255 scale (Wang et al., 2004)."""
    scores = []
    for c in range(x.shape[2]):
        a, b = x[:, :, c], y[:, :, c]
        mu_a = uniform_filter(a, WINDOW)
        mu_b = uniform_filter(b, WINDOW)
        var_a = uniform_filter(a * a, WINDOW) - mu_a * mu_a
        var_b = uniform_filter(b * b, WINDOW) - mu_b * mu_b
        cov = uniform_filter(a * b, WINDOW) - mu_a * mu_b
        num = (2 * mu_a * mu_b + C1) * (2 * cov + C2)
        den = (mu_a * mu_a + mu_b * mu_b + C1) * (var_a + var_b + C2)
        scores.append(np.mean(num / den))
    return float(np.mean(scores))


def mean_ssim(originals, reconstructions):
    """Mean SSIM over a stack of flat 3 x 100 x 100 images in [0, 1]."""
    values = []
    for o, r in zip(originals, reconstructions):
        values.append(ssim_image(to_bgr(o).astype(np.float64), to_bgr(r).astype(np.float64)))
    return float(np.mean(values))


def vae_reconstructions(vae_module, seed, originals):
    """Test images reconstructed by one seed's VAE, using the latent mean as in 12_make_reconstruction_table.py."""
    model = vae_module.VAE()
    checkpoint = os.path.join(CHECKPOINT_DIR, f"{seed}_vae_{EMBEDDING_SIZE}.pth")
    model.load_state_dict(torch.load(checkpoint, map_location=torch.device("cpu")))
    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(torch.as_tensor(originals, dtype=torch.float32))
        return np.clip(model.decode(mu).numpy(), 0, 1)


def pca_reconstructions(seed, images, test_rows):
    """Test images reconstructed from one seed's PCA basis, as in 09_run_pca_features.py."""
    components = np.load(os.path.join(COMPONENT_DIR, f"{seed}_components.npz"))
    mean, basis = components["mean"], components["components"]
    scores = (images[test_rows] - mean) @ basis.T
    return np.clip(scores @ basis + mean, 0, 1)

EMBEDDING_SIZE = 16
N_SEEDS = 50
SEEDS = ([int(s) for s in os.environ["SSIM_SEEDS"].split(",")]
         if "SSIM_SEEDS" in os.environ else list(range(1, N_SEEDS + 1)))

WINDOW = 7
C1 = (0.01 * 255) ** 2
C2 = (0.03 * 255) ** 2



def main():
    vae_module = load_vae_module()
    images = torch.load(require_images(), map_location=torch.device("cpu")).type(torch.float32).numpy()
    images = images.reshape(images.shape[0], -1)

    rows = []
    for seed in SEEDS:
        checkpoint = os.path.join(CHECKPOINT_DIR, f"{seed}_vae_{EMBEDDING_SIZE}.pth")
        components = os.path.join(COMPONENT_DIR, f"{seed}_components.npz")
        if not (os.path.exists(checkpoint) and os.path.exists(components)):
            print(f"seed {seed}: missing VAE checkpoint or PCA components, skipping")
            continue

        _, test_mask, _ = load_keys(seed)
        test_rows = np.where(test_mask)[0]
        originals = images[test_rows]

        vae_ssim = mean_ssim(originals, vae_reconstructions(vae_module, seed, originals))
        pca_ssim = mean_ssim(originals, pca_reconstructions(seed, images, test_rows))
        rows.append({"seed": seed, "n_test_images": len(test_rows),
                     "ssim_VAE": vae_ssim, "ssim_PCA": pca_ssim,
                     "ssim_difference_VAE_minus_PCA": vae_ssim - pca_ssim})
        print(f"seed {seed}: SSIM VAE {vae_ssim:.4f}, PCA {pca_ssim:.4f}")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS_PATH, index=False)

    summary = []
    for column, label in [("ssim_VAE", "VAE"), ("ssim_PCA", "PCA"),
                          ("ssim_difference_VAE_minus_PCA", "VAE minus PCA")]:
        summary.append({"Method": label,
                        "SSIM mean (sd)": f"{metrics[column].mean():.3f} ({metrics[column].std():.3f})",
                        "n seeds": len(metrics)})
    table = pd.DataFrame(summary)
    table.to_csv(TABLE_PATH, index=False)
    print(f"\nSSIM (mean (sd) over {len(metrics)} seeds):")
    print(table.to_string(index=False))
    print(f"\nWrote {METRICS_PATH} and {TABLE_PATH}")


if __name__ == "__main__":
    main()
