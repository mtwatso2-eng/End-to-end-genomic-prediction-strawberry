"""
Step 14 (image experiment): Figure 3, the difference in end-to-end accuracy versus conventional
genomic prediction, for the three genome-to-image methods.

Every value comes from a pipeline output CSV; nothing is typed in or read from a figure:
  - VAE:        end-to-end/endToEndTraitCorrelations.csv   (method == "end-to-end", from step 10)
  - PCs:        PCA/endToEndCorrelations.csv               (from PCA step 09)
  - Raw:        raw/rawEndToEndTraitCorrelations.csv       (from raw step 09)
  - Conventional: rrBLUPextractedTraitCorrelations.csv     (from step 04, the baseline for all three)
Each point is one seed (50 train-test splits) on one trait, as the manuscript's Figure 3 caption describes.

Run order: 01 -> ... -> 09 (raw) -> 10 -> 14. Needs the PCA step 09 and raw step 09 outputs.

Outputs (in end-to-end/figures/):
  figure3_prediction_accuracy_difference.png
  figure3_points.csv     (every plotted value, with its method, trait and seed)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.dirname(EXPERIMENT_DIR)
FIGURE_DIR = os.path.join(EXPERIMENT_DIR, "figures")
FIGURE_PATH = os.path.join(FIGURE_DIR, "figure3_prediction_accuracy_difference.png")
POINTS_PATH = os.path.join(FIGURE_DIR, "figure3_points.csv")

CONVENTIONAL_PATH = os.path.join(IMAGE_DIR, "rrBLUPextractedTraitCorrelations.csv")
VAE_PATH = os.path.join(EXPERIMENT_DIR, "endToEndTraitCorrelations.csv")
PCS_PATH = os.path.join(IMAGE_DIR, "PCA", "endToEndCorrelations.csv")
RAW_PATH = os.path.join(IMAGE_DIR, "raw", "rawEndToEndTraitCorrelations.csv")

# Manuscript Figure 3 order and labels
TRAITS = ["LWR", "R", "G", "B", "Redness"]
SERIES = {"VAE": "tab:orange", "PCs": "tab:green", "Raw": "tab:purple"}
POSITION_OFFSET = {"VAE": -0.25, "PCs": 0.0, "Raw": 0.25}


def load_method(path, method):
    """Test r2 per seed and trait for one method, from a pipeline CSV."""
    table = pd.read_csv(path)
    if "method" in table.columns:
        table = table[table["method"] == method]
    return table[["seed", "trait", "test_r2"]]


def build_points():
    """Method minus conventional test r2, one row per seed, trait and method."""
    conventional = pd.read_csv(CONVENTIONAL_PATH)[["seed", "trait", "test_r2"]]
    methods = {
        "VAE": load_method(VAE_PATH, "end-to-end"),
        "PCs": load_method(PCS_PATH, None),
        "Raw": load_method(RAW_PATH, "raw-predicted"),
    }
    rows = []
    for series, table in methods.items():
        merged = table.merge(conventional, on=["seed", "trait"], suffixes=("_method", "_conventional"))
        merged = merged[merged["trait"].isin(TRAITS)]
        merged["difference"] = merged["test_r2_method"] - merged["test_r2_conventional"]
        merged = merged.dropna(subset=["difference"])
        for _, row in merged.iterrows():
            rows.append({"Trait": row["trait"], "Series": series, "Seed": int(row["seed"]),
                         "Difference": float(row["difference"])})
    return pd.DataFrame(rows)


def draw(points):
    """One group per trait, one violin per method, with black min/max caps, a mean tick and red zero line."""
    fig, ax = plt.subplots(figsize=(12, 6.4))
    for t_index, trait in enumerate(TRAITS, start=1):
        for series, colour in SERIES.items():
            values = points.loc[(points["Trait"] == trait) & (points["Series"] == series), "Difference"].to_numpy()
            if len(values) == 0:
                continue
            x = t_index + POSITION_OFFSET[series]
            if len(values) >= 2:
                parts = ax.violinplot([values], positions=[x], widths=0.22, showextrema=False)
                for body in parts["bodies"]:
                    body.set_facecolor(colour)
                    body.set_edgecolor(colour)
                    body.set_alpha(0.5)
            low, high = values.min(), values.max()
            ax.vlines(x, low, high, color="black", linewidth=1.5)
            ax.hlines([low, high], x - 0.04, x + 0.04, color="black", linewidth=1.5)
            ax.hlines(values.mean(), x - 0.07, x + 0.07, color="black", linewidth=1.5)
            jitter = np.random.default_rng(0).uniform(-0.03, 0.03, len(values))
            ax.scatter(x + jitter, values, s=8, color="black", alpha=0.5)

    ax.axhline(0, color="red", linewidth=2)
    ax.set_xticks(range(1, len(TRAITS) + 1))
    ax.set_xticklabels(TRAITS)
    ax.set_xlabel("Extracted trait")
    ax.set_ylabel("Prediction accuracy difference (r²); method − conventional")
    ax.set_title("Genome-to-image prediction accuracy relative to conventional genomic prediction")
    handles = [Patch(color=colour, alpha=0.5, label=series) for series, colour in SERIES.items()]
    ax.legend(handles=handles, title="Method", loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)
    print(f"Wrote {FIGURE_PATH}")


def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)
    points = build_points()
    points.to_csv(POINTS_PATH, index=False)
    print(f"Wrote {POINTS_PATH} with {len(points)} rows")
    print(points.groupby(["Trait", "Series"])["Difference"].agg(["count", "mean", "std"]).round(4).to_string())
    draw(points)


if __name__ == "__main__":
    main()
