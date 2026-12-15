"""
Step 12 (text experiment): genome-to-text violin plot, formatted like
Revision 1/images/genome-to-image violin plot.png.

One group per extracted trait (Length, Redness). One violin per method, showing the per-seed
difference in test r2 (method minus conventional rrBLUP) for seeds 1-10:
  - Vec2text: endToEndTextCorrelations.csv (Original rows, from 09_get_text_correlations.py)
  - PCs:      PCA/endToEndTextPCACorrelations.csv (Original rows, from 11_run_pca_features.py)
  - Raw:      rawEndToEndCorrelations.csv (Original rows, from score_raw_text.py)
Each violin has black min/max caps, a black mean tick and jittered per-seed points.
Length has few seeds for PCs (2) and Raw (4); the n per method is reported in the CSV, not the figure.

Outputs:
  Revision 1/images/genome-to-text violin plot PCA.png
  Revision 1/text_violin_points.csv (every plotted value, with its series and source)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

PCA_DIR = os.path.dirname(os.path.abspath(__file__))
TEXT_DIR = os.path.dirname(PCA_DIR)
NEW_VERSION_DIR = os.path.dirname(TEXT_DIR)
PROJECT_DIR = os.path.dirname(NEW_VERSION_DIR)
REVISION_DIR = os.path.join(PROJECT_DIR, "Revision 1")
FIGURE_PATH = os.path.join(REVISION_DIR, "images", "genome-to-text violin plot PCA.png")
POINTS_PATH = os.path.join(REVISION_DIR, "text_violin_points.csv")

CONVENTIONAL_PATH = os.path.join(TEXT_DIR, "rrBLUPextractedTraitCorrelations.csv")
E2E_PATH = os.path.join(TEXT_DIR, "endToEndTextCorrelations.csv")
PCA_PATH = os.path.join(PCA_DIR, "endToEndTextPCACorrelations.csv")
RAW_E2E_PATH = os.path.join(TEXT_DIR, "rawEndToEndCorrelations.csv")

TRAITS = {"Extracted_Length": "Length", "Extracted_Redness": "Redness"}
E2E_SERIES = "Vec2text"
PCA_SERIES = "PCs"
RAW_SERIES = "Raw"
COLOURS = {E2E_SERIES: "tab:orange", PCA_SERIES: "tab:green", RAW_SERIES: "tab:purple"}
POSITION_OFFSET = {E2E_SERIES: -0.2, PCA_SERIES: 0.0, RAW_SERIES: 0.2}


def differences(result_path, series):
    """Method minus conventional test r2, one row per seed and trait (seeds with a value only)."""
    conv = pd.read_csv(CONVENTIONAL_PATH).pivot_table(index="seed", columns="trait", values="test_r2")
    result = pd.read_csv(result_path)
    result = result[result["Type"] == "Original"].set_index("Random_Seed")
    rows = []
    for column, label in TRAITS.items():
        diff = (result[column] - conv.loc[result.index, column]).dropna()
        for seed, value in diff.items():
            rows.append({"Trait": label, "Series": series, "Seed": int(seed), "Difference": float(value),
                         "Source": f"computed: {os.path.basename(result_path)} minus rrBLUPextractedTraitCorrelations.csv"})
    return pd.DataFrame(rows)


def draw(points):
    """One group per trait, one violin per method, black min/max caps, mean ticks and a red zero line."""
    fig, ax = plt.subplots(figsize=(12, 6.4))
    trait_labels = list(TRAITS.values())
    for t_index, trait in enumerate(trait_labels, start=1):
        for series in (E2E_SERIES, PCA_SERIES, RAW_SERIES):
            values = points.loc[(points["Trait"] == trait) & (points["Series"] == series), "Difference"].to_numpy()
            if len(values) == 0:
                continue
            x = t_index + POSITION_OFFSET[series]
            colour = COLOURS[series]
            if len(values) >= 2:  # a violin needs at least two points
                parts = ax.violinplot([values], positions=[x], widths=0.18, showextrema=False)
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
    ax.set_xticks(range(1, len(trait_labels) + 1))
    ax.set_xticklabels(trait_labels)
    ax.set_xlabel("Extracted trait")
    ax.set_ylabel("Prediction accuracy difference (r²); end-to-end − conventional")
    ax.set_ylim(-0.65, 0.25)
    ax.set_title("Genome-to-text prediction accuracy relative to conventional genomic prediction")
    handles = [Patch(color=COLOURS[s], alpha=0.5, label=s) for s in (E2E_SERIES, PCA_SERIES, RAW_SERIES)]
    ax.legend(handles=handles, title="Method", loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)
    print(f"Wrote {FIGURE_PATH}")


def main():
    points = pd.concat([differences(E2E_PATH, E2E_SERIES),
                        differences(PCA_PATH, PCA_SERIES),
                        differences(RAW_E2E_PATH, RAW_SERIES)], ignore_index=True)
    points["Difference"] = points["Difference"].astype(float)
    points.to_csv(POINTS_PATH, index=False)
    print(f"Wrote {POINTS_PATH} with {len(points)} rows")
    print(points.groupby(["Trait", "Series"])["Difference"].agg(["count", "mean", "std"]).round(4).to_string())
    draw(points)


if __name__ == "__main__":
    main()
