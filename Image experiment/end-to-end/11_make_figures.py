"""
Step 11 (image experiment) driver: figures for the end-to-end image experiment.

Port of makeFigures.ipynb. Writes PNG files to end-to-end/figures/:
  1. prediction_results_mosaic.png: four clones (seed 1). Columns: original images,
     encoded-decoded images, decoded mean embedding, end-to-end decoded image.
  2. end_to_end_minus_conventional_violin.png: per-seed accuracy difference (end-to-end minus
     conventional) per trait, with the one-sided t-test against -0.1 printed as in the notebook.
  3. end_to_end_vs_conventional_box.png: test r2 by trait and method.
  4. embedding_correlations_heatmap.png: r2 between the 16 VAE embedding components (seed 1).

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10 -> 11
Requires: Image experiment/fullImages.pt, end-to-end/vae_checkpoints/1_vae_16.pth,
          Shared/keys/1_trainKey.csv, Shared/keys/1_testKey.csv,
          end-to-end/vae_embeddings/1_embedding_16.pt (06),
          end-to-end/predicted_embeddings/1_rrBLUPpredictedEmbeddings_16.csv (07),
          end-to-end/endToEndTraitCorrelations.csv (10).

Differences from the notebook:
  - The encoded-decoded panels and the decoded mean embedding use the latent mean (mu) instead of
    a random sample, so the figures are reproducible.
  - The four mosaic clones are fixed to the clones shown in the notebook's output (22, 26, 36, 471).
    The notebook picked them by position in a Python set, which is not reproducible.
  - The mosaic label font is PIL's default font, since the notebook's Linux font path is not
    available here.
"""
import importlib.util
import math
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from matplotlib.patches import Patch
from scipy.stats import ttest_1samp

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(EXPERIMENT_DIR))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(EXPERIMENT_DIR)), "Shared"))
from data_utils import load_keys  # noqa: E402  (shared keys in Shared/)
from image_utils import require_images, to_bgr  # noqa: E402  (image paths and helpers)

CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "vae_checkpoints")
EMBEDDING_DIR = os.path.join(EXPERIMENT_DIR, "vae_embeddings")
PREDICTED_EMBEDDING_DIR = os.path.join(EXPERIMENT_DIR, "predicted_embeddings")
CORRELATIONS_PATH = os.path.join(EXPERIMENT_DIR, "endToEndTraitCorrelations.csv")
FIGURE_DIR = os.path.join(EXPERIMENT_DIR, "figures")

RANDOM_SEED = 1
EMBEDDING_SIZE = 16
MOSAIC_CLONES = [22, 26, 36, 471]
IMAGE_SIZE = (3, 100, 100)
TILE = 1000  # each panel is resized to TILE x TILE, as in the notebook
LABEL_HEIGHT = 100
ROW_LABEL_WIDTH = 300
WHITE = (255, 255, 255)
COLUMN_LABELS = ["Original", "Encoded-decoded", "Decoded mean embedding", "PCA end-to-end", "End-to-end"]
PCA_DIR = os.path.join(os.path.dirname(EXPERIMENT_DIR), "PCA")
PCA_COMPONENT_DIR = os.path.join(PCA_DIR, "components")
PCA_PREDICTED_DIR = os.path.join(PCA_DIR, "predicted_pcs")
PCA_N_COMPONENTS = 16
TRAITS = ["LWR", "R", "G", "B", "Redness"]  # order used by the notebook's plots


def load_module(module_name, filename):
    """Import a numbered pipeline script, as 06_export_vae_embeddings.py does."""
    spec = importlib.util.spec_from_file_location(
        module_name, os.path.join(EXPERIMENT_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def to_rgb_tile(bgr):
    """Resize a BGR image to a TILE x TILE RGB tile (the notebook stores BGR and flips on save)."""
    return cv2.resize(np.ascontiguousarray(bgr[:, :, ::-1]), (TILE, TILE))


def make_grid(bgr_images):
    """Square grid of one clone's images, empty cells black, as the notebook's mosaic cell."""
    n_cols = int(math.ceil(math.sqrt(len(bgr_images))))
    n_rows = n_cols
    grid = np.zeros((n_rows * IMAGE_SIZE[1], n_cols * IMAGE_SIZE[2], 3), dtype=np.uint8)
    for j, image in enumerate(bgr_images):
        row, col = j // n_cols, j % n_cols
        grid[row * IMAGE_SIZE[1]:(row + 1) * IMAGE_SIZE[1], col * IMAGE_SIZE[2]:(col + 1) * IMAGE_SIZE[2]] = image
    return cv2.resize(grid, (TILE, TILE))


def build_mosaic(panels):
    """One row of four panels per clone, with column and row labels, as the notebook's labelled mosaic."""
    rows = []
    for clone_panels in panels:
        row = np.hstack(clone_panels)
        for j in range(1, len(clone_panels)):
            cv2.line(row, (j * TILE, 0), (j * TILE, TILE - 1), WHITE, thickness=2)
        rows.append(row)
    body = np.vstack(rows)
    for i in range(1, len(rows)):
        cv2.line(body, (0, i * TILE), (body.shape[1] - 1, i * TILE), WHITE, thickness=2)

    canvas = np.zeros((LABEL_HEIGHT + body.shape[0], ROW_LABEL_WIDTH + body.shape[1], 3), dtype=np.uint8)
    canvas[LABEL_HEIGHT:, ROW_LABEL_WIDTH:] = body

    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    font = ImageFont.load_default(size=80)
    for j, label in enumerate(COLUMN_LABELS):
        text_width = draw.textbbox((0, 0), label, font=font)[2]
        x = ROW_LABEL_WIDTH + j * TILE + (TILE - text_width) // 2
        draw.text((x, 10), label, font=font, fill=WHITE)
    for i in range(len(rows)):
        draw.text((10, LABEL_HEIGHT + i * TILE + TILE // 2 - 40), f"Clone {i + 1}", font=font, fill=WHITE)
    return pil



def save_mosaic(vae_script, images, accession):
    """Prediction-results mosaic for MOSAIC_CLONES, seed RANDOM_SEED."""
    model = vae_script.VAE()
    model.load_state_dict(torch.load(
        os.path.join(CHECKPOINT_DIR, f"{RANDOM_SEED}_vae_{EMBEDDING_SIZE}.pth"), map_location=torch.device("cpu")))
    model.eval()
    predicted_embeddings = pd.read_csv(os.path.join(
        PREDICTED_EMBEDDING_DIR, f"{RANDOM_SEED}_rrBLUPpredictedEmbeddings_{EMBEDDING_SIZE}.csv")).to_numpy()

    # PCA end-to-end: decode the clone's rrBLUP-predicted PC scores with the seed's PCA basis,
    # using the same float64 projection and clipping as 09_run_pca_features.py
    pca_components = np.load(os.path.join(PCA_COMPONENT_DIR, f"{RANDOM_SEED}_components.npz"))
    pca_mean = pca_components["mean"].astype(np.float64)
    pca_basis = pca_components["components"].astype(np.float64)
    pca_predicted = pd.read_csv(os.path.join(
        PCA_PREDICTED_DIR, f"{RANDOM_SEED}_rrBLUPpredictedPCs_{PCA_N_COMPONENTS}.csv")).to_numpy(dtype=np.float64)

    panels = []
    with torch.no_grad():
        for clone in MOSAIC_CLONES:
            rows = np.where(accession == clone)[0]
            mu, _ = model.encode(torch.as_tensor(images[rows], dtype=torch.float32))
            originals = [to_bgr(images[r]) for r in rows]
            encoded_decoded = [to_bgr(f) for f in model.decode(mu).numpy()]
            mean_decoded = to_bgr(model.decode(mu.mean(dim=0)).numpy())
            end_to_end = to_bgr(
                model.decode(torch.as_tensor(predicted_embeddings[clone], dtype=torch.float32)).numpy())
            pca_end_to_end = to_bgr(np.clip(pca_predicted[clone] @ pca_basis + pca_mean, 0, 1))
            panels.append([
                to_rgb_tile(make_grid(originals)),
                to_rgb_tile(make_grid(encoded_decoded)),
                to_rgb_tile(mean_decoded),
                to_rgb_tile(pca_end_to_end),
                to_rgb_tile(end_to_end),
            ])

    mosaic = build_mosaic(panels)
    path = os.path.join(FIGURE_DIR, "prediction_results_mosaic.png")
    mosaic.save(path)
    print(f"Wrote {path} with shape {np.array(mosaic).shape}")


def plot_differences(correlations):
    """Violin plot of end-to-end minus conventional test r2 per seed, with the notebook's t-test."""
    wide = correlations.pivot_table(index=["seed", "trait"], columns="method", values="test_r2").reset_index()
    wide["difference"] = wide["end-to-end"] - wide["conventional"]

    # Seeds whose end-to-end accuracy is undefined (constant predicted LWR) are dropped, and reported
    data = [wide.loc[wide["trait"] == t, "difference"].dropna().to_numpy() for t in TRAITS]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.violinplot(data, positions=range(1, len(TRAITS) + 1), showmeans=True)
    rng = np.random.default_rng(0)
    for i, values in enumerate(data):
        jitter = rng.uniform(-0.05, 0.05, len(values))
        ax.scatter(np.full(len(values), i + 1) + jitter, values, s=8, color="black", alpha=0.5)
    ax.axhline(0, color="red", linewidth=2)
    ax.set_xticks(range(1, len(TRAITS) + 1))
    ax.set_xticklabels(TRAITS)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel("Trait")
    ax.set_ylabel("Prediction Accuracy Difference (End-to-end - Conventional)")
    ax.set_title("Prediction Accuracy Difference (End-to-end - Conventional)")
    fig.tight_layout()
    path = os.path.join(FIGURE_DIR, "end_to_end_minus_conventional_violin.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")

    for trait in TRAITS:
        values = wide.loc[wide["trait"] == trait, "difference"].dropna()
        _, p_value = ttest_1samp(values, popmean=-0.1, alternative="less")
        print(f"{trait}: n = {len(values)} seeds, p-value (difference < -0.1) = {p_value:.4g}")


def plot_box(correlations):
    """Test r2 by trait and method."""
    methods = ["conventional", "end-to-end"]
    colours = {"conventional": "tab:blue", "end-to-end": "tab:orange"}
    fig, ax = plt.subplots(figsize=(9, 6))
    for k, method in enumerate(methods):
        data = [correlations.loc[(correlations["trait"] == t) & (correlations["method"] == method), "test_r2"]
                .dropna().to_numpy() for t in TRAITS]
        positions = np.arange(len(TRAITS)) + (k - 0.5) * 0.35
        box = ax.boxplot(data, positions=positions, widths=0.3)
        for patch in box["boxes"]:
            patch.set_color(colours[method])
    ax.set_xticks(range(len(TRAITS)))
    ax.set_xticklabels(TRAITS)
    ax.set_xlabel("Trait")
    ax.set_ylabel("Test r2[predicted, known]")
    ax.set_title("Test prediction accuracy by method")
    ax.legend(handles=[Patch(color=colours[m], label=m) for m in methods], title="Method")
    fig.tight_layout()
    path = os.path.join(FIGURE_DIR, "end_to_end_vs_conventional_box.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def plot_embedding_correlations():
    """r2 between the VAE embedding components (latent means, seed RANDOM_SEED)."""
    embeddings = torch.load(os.path.join(EMBEDDING_DIR, f"{RANDOM_SEED}_embedding_{EMBEDDING_SIZE}.pt"),
                            map_location="cpu").numpy()
    correlations = np.corrcoef(embeddings, rowvar=False) ** 2

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(correlations, cmap="viridis")
    colourbar = fig.colorbar(image, ax=ax)
    colourbar.set_label(r"$r^2$")
    fig.tight_layout()
    path = os.path.join(FIGURE_DIR, "embedding_correlations_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")

    off_diagonal = correlations[~np.eye(*correlations.shape, dtype=bool)]
    print(f"Mean embedding r2: {correlations.mean():.4f}; mean off-diagonal r2: {off_diagonal.mean():.4f}")


def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)
    vae_script = load_module("train_vae", "05_train_vae.py")

    images = torch.load(require_images(), map_location=torch.device("cpu")).type(torch.float32).numpy()
    images = images.reshape(images.shape[0], -1)
    _, _, accession = load_keys(RANDOM_SEED)

    save_mosaic(vae_script, images, accession)
    del images

    correlations = pd.read_csv(CORRELATIONS_PATH)
    print("\nMean test r2 by trait and method:")
    print(correlations.groupby(["trait", "method"])["test_r2"].mean().round(3).to_string())
    plot_differences(correlations)
    plot_box(correlations)
    plot_embedding_correlations()


if __name__ == "__main__":
    main()
