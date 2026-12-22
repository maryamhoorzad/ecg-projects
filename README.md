# ECG projects: CISC 839 (explanations) + CISC 834 (negative flips) on PTB-XL

This repository is the replication package for two course projects that share the same data and signal models:

- **CISC 839 — "Do ECG Models Look at the Right Leads? Explanation Correctness for Myocardial Infarction from Signals and Images"** (folder `cisc839/`, notebooks 01–05, 07, 09, 12)
- **CISC 834 — negative flips and focal distillation** (folder `cisc834/`, notebooks 06, 08, 10, 11)

Processed data, generated images, trained models and all result tables are in a public Google Drive folder:
https://drive.google.com/drive/folders/1awhk7hTDG918Tdfbvs_oHOieiAtcJnQu

## Repository structure

```
shared/      data loading and labels (data.py), models (models.py), training (train.py), metrics (metrics.py)
cisc839/     image data (image_data.py), image model (image_model.py), Grad-CAM (gradcam.py),
             lead regions from ECG-Image-Kit boxes (lead_regions.py), signal occlusion (occlusion.py),
             final-analysis helpers (rq2.py), ECG-Image-Kit launcher fix (eik_launcher.py)
cisc834/     negative-flip metrics and focal distillation
notebooks/   Colab notebooks, numbered in the order they were run
```

## Data

- **PTB-XL 1.0.3** (PhysioNet, CC BY 4.0): https://physionet.org/content/ptb-xl/1.0.3/ — not copied into this repository; notebook 02 downloads the 100 Hz records from the public PhysioNet S3 bucket.
- Classes: normal (NORM), inferior MI (IMI, ILMI, IPMI, IPLMI), anterior MI (AMI, ASMI, ALMI); only statements with 100% likelihood (`shared/data.py`, `label_of`).
- Split by patient with `strat_fold`: folds 1–8 train (7,665 ECGs), fold 9 validation (919), fold 10 test (932).

## How to reproduce (Google Colab, T4 GPU)

1. Copy the shared Drive folder to `My Drive/ECG_projects/` (same layout as in the shared folder).
2. In Colab, add a secret `GITHUB_TOKEN` (a GitHub token with read access to this repository) and allow notebook access. The first cell of every notebook clones this repository with it. (Not needed if the repository is cloned another way.)
3. Run the notebooks in this order. Each step saves its output to Drive and **skips itself if the output already exists** (models: `model.pt` + `run_info.json` with commit, seed and settings; results: CSV files).

| Notebook | What it does | Main output on Drive |
|---|---|---|
| `01_data_check` | checks labels and split counts | — |
| `02_train_signal` | downloads PTB-XL 100 Hz, caches arrays, trains the 1D CNN (seeds 0–4) | `data/cache/ptbxl100_3class.npz`, `models/signal_cnn_seed*` |
| `03_occlusion_signals` | first occlusion experiments (zeros vs. normal replacement) | `CISC839_explanations/results/occlusion_*.csv` |
| `04_make_images` | generates clean ECG images with ECG-Image-Kit (commit 27b90f5) | `data/images_clean/eik_out.zip`, `chosen_ecgs.csv` |
| `05_train_image` | fine-tunes ResNet-18 on the images (seeds 0–4, ~12 min each) | `models/image_resnet18_seed*` |
| `07_gradcam` | first Grad-CAM lead-share analysis | `CISC839_explanations/results/gradcam_shares_val_seed0.csv` |
| `09_distorted_images` | generates the 3 distortion levels (L1–L3) for the validation ECGs | `data/images_distorted/dist_out.zip` |
| `12_final_analysis` | **all results in the CISC 839 final report** | `CISC839_explanations/results/final/` |

## Where each result of the CISC 839 report comes from (notebook 12)

| Report | Cell | File in `results/final/` |
|---|---|---|
| Table: accuracy (val) | 4–5, 10 | `accuracy_val_levels.csv`, `accuracy_val_signal.csv` |
| Table: accuracy (test) | 9 | `accuracy_test.csv` |
| Table: occlusion, signal model | 8, 9 | `signal_occlusion_val.csv`, `signal_occlusion_test.csv` |
| Table: occlusion, image model | 12 | `image_occlusion.csv` |
| Table: Grad-CAM shares, "top" share, sub-codes | 5, 9, 10 | `table_expected_share_levels.csv`, `gradcam_shares_test.csv`, `table_top_is_expected.csv`, `table_subcode_clean.csv` |
| Figure + table: distortion levels | 4, 5, 7 | `fig_rq2_levels.pdf`, `table_accuracy_levels.csv` |
| Brightness correction | extra cell after 4 | `accuracy_val_levels_brightfix.csv` |
| Table: darkening / blur (val + test) | 11 | `accuracy_simple_distortions.csv`, `table_expected_share_simple.csv` |
| Table: error detection | 6 | `table_error_detection.csv`, `table_error_detection_ci.csv` |
| **Check of every number in the report** | 13 | prints all tables above from the saved CSV files (no GPU needed) |

Cell 7 (the figure) and Cell 13 (the number check) read only the saved CSV files, so they can be run on their own after mounting Drive.

Notebook 12 only needs the trained models, the clean and distorted image zips, `chosen_ecgs.csv` and the cached signals from the shared Drive folder, so the final results can be reproduced without retraining (about 30 minutes on a T4).

## Requirements

Python 3 with `numpy`, `pandas`, `torch`, `torchvision`, `scikit-learn`, `wfdb`, `Pillow`, `matplotlib`, `opencv-python` (all preinstalled in Colab except `wfdb`, which the notebooks install).
