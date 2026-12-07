# LiteDense: lightweight real-time crowd density estimation

Code, protocols and per-image results for the paper

> **LiteDense: Lightweight Real-Time Crowd Density Estimation with Multi-Seed Evaluation and End-to-End Latency Analysis**
> Rohit Kumar Singh, Rakesh Sahu, Manoj Kumar Singh (corresponding author: manoj.singh@jaipur.manipal.edu).
> Manuscript under review.

LiteDense is a 0.89 M-parameter density regressor (4.29 GMACs per 1280×720 frame) built from a truncated
ImageNet-pretrained MobileNetV3-Large, two-scale fusion and a dilated depthwise context module. The repository
holds everything needed to repeat the study: CSRNet, MobileCount and 1/4-CSRNet trained under one protocol on
ShanghaiTech Parts A and B and UCF-QNRF, with five seeds per configuration (170 runs), validation-only model
selection, analyses fixed before the test set was used, and an end-to-end latency protocol (JPEG images, H.264
video with hardware decoding, TensorRT).

## Main results

Test MAE, mean ± standard deviation over five seeds (collapsed runs excluded). Reproduce this table from the stored
per-image predictions with `python scripts/summarise_results.py --check`.

| Model | Params | GMACs (1280×720) | Part A | Part B | UCF-QNRF |
|---|---|---|---|---|---|
| LiteDense A4 (DM-Count) | 0.89 M | 4.29 | 74.9 ± 3.3 | 11.6 ± 0.8 | 110.7 ± 6.5 |
| CSRNet, DM-Count, 200 epochs | 16.26 M | 380.61 | 79.6 ± 12.6 | 9.6 ± 1.1 | 102.1 ± 2.3 |
| CSRNet, DM-Count, 400 epochs | 16.26 M | 380.61 | 73.4 ± 0.7 | 9.3 ± 0.8 | – |
| MobileCount (re-implemented), DM-Count | 3.40 M | 7.21 | 98.2 ± 6.3 | 15.0 ± 0.7 | 143.8 ± 14.3 |
| 1/4-CSRNet, DM-Count | 1.02 M | 24.09 | 112.2 ± 13.1 | 13.4 ± 1.0 | – |

End-to-end speed of LiteDense on an NVIDIA T4 at 1280×720, batch 1: 18.0 FPS with CPU JPEG decoding (the
pre-declared test), 74.2 FPS (FP32) and 107.4 FPS (FP16) on H.264 video with hardware decoding, and 246.8 FPS with a
TensorRT FP16 engine (`results/stage9_speed_*.csv`, `results/stage9c_*.csv`).

## Repository layout

```
crowdlib/            the Python package used by every notebook
  models.py          LiteDense, CSRNet (incl. 1/4-width variant), MobileCount re-implementation, complexity counting
  losses.py          pixel-wise L2 and DM-Count (port of the official implementation) with the windowed exact solver
  density.py prep.py data.py   annotation cleaning, density maps, datasets and augmentation
  train.py experiments.py      training loop, run plans and resumable chunks for Colab/Kaggle
  evaluate.py posthoc.py analysis.py   test evaluation, bootstrap intervals, Holm correction, density bins
  revision.py revision_analysis.py     follow-up experiments (called "revision" in code, "follow-up" in the paper)
  qnrf.py            UCF-QNRF preparation (resize to a 2048-pixel maximum side, stratified validation split)
  speed.py speed_video.py      model-only, JPEG end-to-end, H.264/NVDEC, overlapped pipeline, ONNX/TensorRT timing
  figures.py selftest.py
notebooks/           the Colab and Kaggle notebooks in the order they were run (see below)
notebooks/builders/  scripts that generate those notebooks from the package source
splits/              validation splits (ShanghaiTech A/B and UCF-QNRF), count-stratified, seed 2026
results/             every result file behind the paper's tables and figures (see results/README.md)
scripts/             summarise_results.py: recomputes the accuracy table from per-image predictions
tests/               synthetic end-to-end test of data preparation (no dataset needed)
```

## Installation

```bash
git clone https://github.com/rohittheprofessor/litedense-crowd-counting.git
cd litedense-crowd-counting
pip install -r requirements.txt
python -c "from crowdlib import selftest; selftest.run()"   # 8 numerical checks
python tests/test_e2e.py                                    # synthetic data-preparation test
```

The experiments used Python 3.13, PyTorch 2.11 (CUDA 13.0) and NVIDIA T4 GPUs on Google Colab and Kaggle. The
video and TensorRT timings additionally used TorchCodec 0.11, ONNX and TensorRT 11.4.

## Data

The datasets are not redistributed. Download them from their authors:

* **ShanghaiTech Parts A and B** (Zhang et al., CVPR 2016), from the authors' official repository. The notebooks
  check the archive's SHA-256 checksum.
* **UCF-QNRF** (Idrees et al., ECCV 2018). The official download was unavailable during the study; the copy used is
  the Kaggle dataset `kokunsyu/ucf-qnrf-eccv18`, prepared by `crowdlib/qnrf.py` (1,201 training and 334 test images).

`splits/` holds the fixed validation splits: 30 of 300 Part A, 40 of 400 Part B and 120 of 1,201 UCF-QNRF training
images, chosen one per count-sorted chunk with seed 2026. The ShanghaiTech splits were rebuilt with the original code
from `results/dataset_manifest.csv` and match the validation images in `results/val_predictions/` exactly. The test
sets are used only for the single final evaluation.

## Reproducing the study

Run the notebooks in this order (Colab unless marked Kaggle). Each one mounts Google Drive and keeps its state in a
`crowd_density_project/` folder, so a disconnected session resumes where it stopped.

| Step | Notebook | Purpose |
|---|---|---|
| 1 | `Stage1_2_Environment_and_Dataset` | environment record, dataset checksum, manifest, validation split |
| 2 | `Stage3_4_Density_Maps`, `Stage3b_OOB_Fix_v2` | annotation cleaning and density maps |
| 3 | `Stage5_Data_Pipeline_and_CSRNet` | data pipeline and CSRNet checks |
| 4 | `Stage6_LiteDense_DMCount_Trainer` | LiteDense and DM-Count trainer |
| 5 | `Stage7_FastSolver_LR_Selection`, `Stage7b_Validation_Noise_and_Schedule` | windowed-solver check, learning-rate selection on seed 0 |
| 6 | `Stage8_Main_Experiments`, `Stage8K_Prepare_Kaggle_Package`, `Kaggle_Chunk_Runner` (Kaggle) | the 80 main-study runs |
| 7 | `Stage9_Test_Evaluation_and_Speed` | frozen collapse flags, single test evaluation, speed (H1–H4) |
| 8 | `Stage9b_FollowUp_GPU_Decoding`, `Stage9c_Video_TensorRT_Speed` | GPU-decoding, H.264 video and TensorRT timing |
| 9 | `Revision_QNRF_Prepare_Kaggle`, `Revision_Runner_Kaggle` (Kaggle) | the 90 follow-up runs (ShanghaiTech and UCF-QNRF) |
| 10 | `Stage9R_Revision_Test_Evaluation` | follow-up test evaluation, run with `STAGE = "SH"`, then `STAGE = "Q"` |

The notebooks in `notebooks/` were regenerated from `notebooks/builders/` with the final version of `crowdlib`, so
the package code they write to Drive is the code in this repository. To rebuild one:
`python notebooks/builders/build_nb9r.py` (needs `nbformat`).

**Protocol integrity.** The analysis rules (collapse rule, comparisons, Holm families, H1 margin, H4 target) were
written into code and hashed before any test prediction existed (`results/stage9_frozen_decisions.json`). The
follow-up experiments were specified in full and hashed before training (protocol SHA-256 `2a9a7b15…cd233196`), and
two recorded amendments (He initialisation for 1/4-CSRNet; a staged final evaluation) were hashed before any follow-up
test evaluation (`results/plans/`, `results/stage9R_*_frozen_decisions.json`).

## Licence and third-party code

The code is released under the MIT licence (`LICENSE`). The DM-Count loss in `crowdlib/losses.py` is ported from the
official implementation (MIT licence); see `THIRD_PARTY_NOTICES.md`. MobileCount was re-implemented from the paper and
the authors' public model definition; no code was copied, because that repository carries no licence. The timing video
(Pexels video 27946985 by Karma Rayshar, Pexels licence) is not included.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`; the entry will be updated with the journal reference
on publication).
