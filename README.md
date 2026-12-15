# A comparison of end-to-end genomic prediction of images and1
text with conventional methods
This repository contains the code for the genome-to-image and genome-to-text prediction experiments described in "A comparison of end-to-end genomic prediction of images and1
text with conventional methods" by Watson et al., 2026 (in review).

## Starting inputs

- `Image experiment/fullImages.pt`: 13,922 strawberry images, shape (N, 3, 100, 100), float32 in [0, 1].
  Channels are in **BGR order** (channel 0 = blue, channel 2 = red), because the images were read
  with `cv2.imread` in `preprocessImages.ipynb`. The colour traits (R, G, B, Redness) convert to RGB
  once in `image_utils.trait_channels`; LWR and shape index use the BGR array directly.
  This is the starting point for the image pipeline. The raw-image preprocessing step
  (`preprocessImages`) is not part of this pipeline; it is kept only as the original notebook
  for reference.
- `Shared/fullGeno.pt`: genotype matrix, shape (13,922, 49,470), with NaN for missing markers.
  Rows are duplicates of 563 unique individuals.
- `Image experiment/Progeny_geno.csv`, `Image experiment/Parent_geno.csv`: raw genotype tables used
  by step 01 for alignment.

## Run order

The image experiment is organised into sub-experiment folders. Shared data and code stay in `Image experiment/`:

- `image_utils.py`: image paths and the image-trait helpers used by the end-to-end, PCA and raw steps.
- `fullImages.pt`, `Progeny_geno.csv`, `Parent_geno.csv`, `predicted_traits/`, `rrBLUPextractedTraitPredictor.R`, `rrBLUPextractedTraitCorrelations.csv`.

Shared steps (run from `Image experiment/`):

1. `01_preprocess_genotypes.py`: aligns genotypes; prints the aligned shape.
2. `03_extract_image_phenotypes.py`: writes `Shared/fullPhenotypes.csv` (LWR, B, G, R, Redness).
3. `04_run_rrblup_extracted_traits.py`: rrBLUP prediction of extracted traits into `predicted_traits/`.

End-to-end (`Image experiment/end-to-end/`):

4. `05_train_vae.py`: trains one VAE per seed (1000 epochs) into `vae_checkpoints/`.
   Pass seeds to train a subset, e.g. `python3 05_train_vae.py 47 48`.
5. `06_export_vae_embeddings.py`: encodes all images into `vae_embeddings/`.
6. `07_run_rrblup_embeddings.py`: rrBLUP prediction of VAE embeddings into `predicted_embeddings/`.
10. `10_get_correlations.py`: decodes the rrBLUP-predicted embeddings of each test clone and compares end-to-end test accuracy of LWR, B, G, R and Redness with the conventional rrBLUP trait predictions from step 04. Shape index is computed by the shared helper but not scored, as in the notebook. Writes `endToEndTraitCorrelations.csv`.
11. `11_make_figures.py`: writes PNG figures to `end-to-end/figures/`: the prediction mosaic, the end-to-end minus conventional difference plot with its t-test, the accuracy box plot, and the VAE embedding correlation heatmap. Needs step 10 first.
12. `12_make_reconstruction_table.py`: VAE reconstruction of each seed's test images (pixel MSE on the 0-255 scale, and r² for LWR, R, G, B and Redness). Writes `reconstruction_metrics.csv` and `table1_vae_reconstruction.csv` (VAE rows of manuscript Table 1). Needs step 05 outputs. The PCA rows of Table 1 are written by `PCA/09_run_pca_features.py` into `PCA/reconstruction_metrics.csv`; no script yet assembles them into the Table 1 layout.
13. `13_make_ssim_table.py`: SSIM of VAE and PCA reconstructions, writes `ssim_metrics.csv` and `ssim_table.csv`. Needs step 05 and PCA step 09.
14. `14_make_figure3.py`: Figure 3 (end-to-end minus conventional accuracy for VAE, PCs and raw-predicted features). Reads only pipeline CSVs and writes `figures/figure3_prediction_accuracy_difference.png` and `figures/figure3_points.csv`. Needs steps 04, 09 (raw), 10 and PCA step 09.

PCA (`Image experiment/PCA/`):

9. `09_run_pca_features.py`: TruncatedSVD (16 components, fit on training images per seed), reconstruction metrics, rrBLUP of PC scores via `rrBLUPPCPredictor.R`, and end-to-end decoding into this folder. Needs step 05 and step 07 outputs for the VAE comparison.

Raw (`Image experiment/raw/`):

8. `08_run_rrblup_raw_features.py`: rrBLUP prediction of raw pixel features (clone means) via `predictingRawImageFeatures.R`, writing into `raw/rawFeatures/`.
9. `09_run_raw_end_to_end.py`: decodes each test clone's rrBLUP-predicted pixels into an image and scores its extracted traits against the clone means, the same way as step 10. Writes `rawEndToEndTraitCorrelations.csv` (method `raw-predicted`). Needs step 08.

Shared (in `Shared/`):

- `02_build_random_sets.py`: builds 50 train/test splits of the 563 unique individuals into `keys/`.
  Run this before step 04 and step 07.
- `data_utils.py`: paths and helpers for the shared genotype, key and phenotype data (unique
  individuals, clone labels, `load_keys`). Used by the image steps and by `02`.
- `fullPhenotypes.csv`: image-derived traits, written by image step 03 and read by image steps 04 and 10
  and by the text steps.

## Setup on a new device

1. Python 3.9 or newer, then `python3 -m pip install -r requirements.txt`.
2. R, then `Rscript install_R_packages.R` (installs rrBLUP, data.table, magrittr, dplyr, readr).
   `Rscript` must be on the PATH; the Python drivers call it directly.
3. For the text steps that call the OpenAI API (01, 02, 04, 09), put the key in `Shared/OpenAI_key.txt`
   or set `OPENAI_API_KEY`. The key file is git-ignored.
4. Data: this repo holds code only. The input data are downloaded from
   [Zenodo record 19360861](https://zenodo.org/records/19360861) the first time a step needs them:
   `Shared/fullGeno.pt` (5.5 GB) and `Image experiment/fullImages.pt` (1.7 GB). Each file is checked against
   the record's MD5 checksum, and a matching local copy is reused. Everything else is generated by the
   numbered steps, in run order. Step 02 writes `Shared/keys/`, step 03 writes `Shared/fullPhenotypes.csv`,
   and the text steps 01 and 04 write `textPhenotypes.csv` and `embeddings.csv`, so run those before step 05.
   The progeny and parent genotype CSVs (only step 01 reads them) are also not in the repo.
5. Step 08 (vec2text decoding) downloads a pretrained corrector and is practical only with a CUDA GPU.
   The code falls back to CPU, which is much slower.

All paths are resolved from each file's location, so the project runs from any folder.

## Dependencies

- Python: torch, numpy, pandas, opencv-python, scikit-learn, matplotlib, scipy, Pillow.
- R: rrBLUP, data.table, magrittr, dplyr, readr.
- Steps 04 and 07 call `Rscript`; they run the R predictors with the GRM from `A.mat()`.

## Text experiment

Ported from the notebooks in `Text experiment/` into numbered scripts, run from `Text experiment/`.
Shared helpers are in `text_utils.py`; the rrBLUP predictor is `rrBLUPTextPredictor.R`.
Requires `OPENAI_API_KEY` in the environment for steps 01, 02, 04 and 09.

1. `01_generate_text_descriptions.py`: 3-4 word descriptions from the phenotypes, writes `textPhenotypes.csv`.
2. `02_extract_length_redness.py`: numeric length and redness extracted from each description.
3. `03_build_raw_text_features.py`: character codes of each description, writes `rawTextFeatures.csv`.
4. `04_embed_descriptions.py`: ada-002 embeddings, writes `embeddings.csv`.
5. `05_run_rrblup_extracted_text_traits.py`: rrBLUP prediction of extracted length and redness into `predicted_traits/`.
6. `06_run_rrblup_embeddings.py`: rrBLUP prediction of the embeddings into `predicted_embeddings/`.
7. `07_run_rrblup_raw_text_features.py`: rrBLUP prediction of raw character codes into `predicted_raw/`.
8. `08_decode_predicted_embeddings.py`: vec2text decoding of predicted embeddings into `decoded_text/` (GPU advised).
9. `09_get_text_correlations.py`: end-to-end accuracy, with a shuffled control, into `endToEndTextCorrelations.csv`.
10. `10_make_figures.py`: figures into `figures/`.

The notebooks' hard-coded OpenAI keys are not carried over.
