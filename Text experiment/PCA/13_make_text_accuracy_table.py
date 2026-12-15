"""
Step 13 (text experiment): text prediction accuracy table, including the PCA end-to-end accuracy.

Rows (test r2 per seed, summarised over seeds):
  - Conventional: rrBLUP prediction of the extracted traits from genotypes (rrBLUPextractedTraitCorrelations.csv)
  - End-to-end (vec2text): decoded text -> chat-model traits (endToEndTextCorrelations.csv, Original rows)
  - End-to-end shuffled control (endToEndTextCorrelations.csv, Shuffled rows)
  - PCA end-to-end: decoded PCA-score text -> chat-model traits (PCA/endToEndTextPCACorrelations.csv, Original rows)
  - PCA end-to-end shuffled control (PCA/endToEndTextPCACorrelations.csv, Shuffled rows)

Output:
  Revision 1/text_prediction_accuracy_table.csv (one row per method and trait; mean, SD, n seeds)
  Revision 1/text_prediction_accuracy_table.md  (same table as Markdown)
"""
import os

import pandas as pd

PCA_DIR = os.path.dirname(os.path.abspath(__file__))
TEXT_DIR = os.path.dirname(PCA_DIR)
NEW_VERSION_DIR = os.path.dirname(TEXT_DIR)
PROJECT_DIR = os.path.dirname(NEW_VERSION_DIR)
REVISION_DIR = os.path.join(PROJECT_DIR, "Revision 1")
CSV_OUT = os.path.join(REVISION_DIR, "text_prediction_accuracy_table.csv")
MD_OUT = os.path.join(REVISION_DIR, "text_prediction_accuracy_table.md")

CONVENTIONAL_PATH = os.path.join(TEXT_DIR, "rrBLUPextractedTraitCorrelations.csv")
END_TO_END_PATH = os.path.join(TEXT_DIR, "endToEndTextCorrelations.csv")
PCA_PATH = os.path.join(PCA_DIR, "endToEndTextPCACorrelations.csv")
RAW_E2E_PATH = os.path.join(TEXT_DIR, "rawEndToEndCorrelations.csv")

TRAITS = {"Extracted_Length": "Length", "Extracted_Redness": "Redness"}


def summarise(values):
    """Mean, SD and number of non-missing seeds."""
    values = values.dropna()
    return {"mean": values.mean(), "sd": values.std(), "n_seeds": int(values.size)}


def main():
    conv = pd.read_csv(CONVENTIONAL_PATH)
    e2e = pd.read_csv(END_TO_END_PATH)
    pca = pd.read_csv(PCA_PATH)
    raw = pd.read_csv(RAW_E2E_PATH)
    # Restrict the conventional baseline to the seeds shared by all three end-to-end methods
    shared = sorted(set(e2e["Random_Seed"]) & set(pca["Random_Seed"]) & set(raw["Random_Seed"]))
    conv = conv[conv["seed"].isin(shared)]

    rows = []

    def add(method, frame, column, trait_label, value_column="test_r2"):
        s = summarise(frame[column])
        rows.append({"Method": method, "Trait": trait_label, **s})

    for col, label in TRAITS.items():
        add("Conventional (rrBLUP, genotype to extracted trait)",
            conv[conv["trait"] == col], "test_r2", label)
        add("End-to-end text (vec2text), original",
            e2e[e2e["Type"] == "Original"], col, label)
        add("End-to-end text (vec2text), shuffled control",
            e2e[e2e["Type"] == "Shuffled"], col, label)
        add("PCA end-to-end text, original",
            pca[pca["Type"] == "Original"], col, label)
        add("PCA end-to-end text, shuffled control",
            pca[pca["Type"] == "Shuffled"], col, label)
        add("Raw end-to-end text, original",
            raw[raw["Type"] == "Original"], col, label)
        add("Raw end-to-end text, shuffled control",
            raw[raw["Type"] == "Shuffled"], col, label)

    table = pd.DataFrame(rows)
    table.to_csv(CSV_OUT, index=False)

    lines = ["| Method | Trait | Mean r² | SD | n seeds |", "|---|---|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(f"| {r['Method']} | {r['Trait']} | {r['mean']:.4f} | {r['sd']:.4f} | {r['n_seeds']} |")
    with open(MD_OUT, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nWrote {CSV_OUT}")
    print(f"Wrote {MD_OUT}")


if __name__ == "__main__":
    main()
