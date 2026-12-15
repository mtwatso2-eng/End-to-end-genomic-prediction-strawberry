"""
Step 10 (text experiment): figures for the text pipeline.

Port of plotCorrelations.ipynb (end-to-end minus conventional violin plot with a one-sample t-test)
and of its embedding correlation heatmap. Matplotlib replaces plotly so the figures match the image
pipeline's 11_make_figures.py.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10
Requires: Text experiment/endToEndTextCorrelations.csv (step 09),
          Text experiment/rrBLUPextractedTraitCorrelations.csv (step 05),
          Text experiment/embeddings.csv (step 04)
Output:   Text experiment/figures/end_to_end_minus_conventional.png,
          Text experiment/figures/embedding_correlations.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ttest_1samp  # noqa: E402

TEXT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TEXT_DIR)
from text_utils import EMBEDDINGS_PATH, EXTRACTED_TRAITS, FIGURE_DIR  # noqa: E402

CONVENTIONAL_PATH = os.path.join(TEXT_DIR, "rrBLUPextractedTraitCorrelations.csv")
END_TO_END_PATH = os.path.join(TEXT_DIR, "endToEndTextCorrelations.csv")
LABELS = {"Extracted_Length": "Length", "Extracted_Redness": "Redness"}


def difference_by_seed(conventional, end_to_end):
    """End-to-end minus conventional test r2, one value per seed and trait."""
    conv = conventional.pivot_table(index="seed", columns="trait", values="test_r2")
    e2e = end_to_end[end_to_end["Type"] == "Original"].set_index("Random_Seed")[EXTRACTED_TRAITS]
    conv = conv[EXTRACTED_TRAITS].loc[e2e.index]
    return e2e - conv


def plot_differences(diff, path):
    """Box plot of the per-seed differences, with the one-sample t-test p value in the title."""
    fig, ax = plt.subplots(figsize=(6, 5))
    data = [diff[col].dropna().to_numpy() for col in EXTRACTED_TRAITS]
    ax.boxplot(data, labels=[LABELS[c] for c in EXTRACTED_TRAITS])
    for i, values in enumerate(data, start=1):
        ax.scatter(np.full(len(values), i), values, alpha=0.5, s=12)
    ax.axhline(0, color="red", linewidth=1.5)
    p_values = [ttest_1samp(values, 0).pvalue for values in data]
    ax.set_title("Prediction accuracy difference (end-to-end - conventional)\n"
                 + ", ".join(f"{LABELS[c]} p={p:.3g}" for c, p in zip(EXTRACTED_TRAITS, p_values)))
    ax.set_ylabel("r$^2$ difference")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_embedding_correlations(path):
    """Heatmap of squared correlations between ada-002 embedding components (as the notebook)."""
    embeddings = pd.read_csv(EMBEDDINGS_PATH, header=None).to_numpy()
    corr = np.corrcoef(embeddings, rowvar=False) ** 2
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(corr, cmap="viridis")
    fig.colorbar(image, ax=ax, label="r$^2$")
    ax.set_title("Embedding component correlations")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return float(np.mean(corr))


def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)
    conventional = pd.read_csv(CONVENTIONAL_PATH)
    end_to_end = pd.read_csv(END_TO_END_PATH)

    diff = difference_by_seed(conventional, end_to_end)
    plot_differences(diff, os.path.join(FIGURE_DIR, "end_to_end_minus_conventional.png"))
    mean_r2 = plot_embedding_correlations(os.path.join(FIGURE_DIR, "embedding_correlations.png"))
    print(f"Wrote figures to {FIGURE_DIR}; mean embedding r2 = {mean_r2:.4f}")


if __name__ == "__main__":
    main()
