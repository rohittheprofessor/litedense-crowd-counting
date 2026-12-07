# Results

Every number in the paper's tables and figures comes from the files here. Nothing in this folder was edited by hand.

| Files | Content |
|---|---|
| `test_predictions/*.csv` | per-image test predictions of all 170 runs (`run, name, gt, pred, err, best_epoch`); run names are `main_<part>_<config>_s<seed>` (main study) and `rev_<experiment>_<part>_<config>_s<seed>` (follow-up) |
| `val_predictions/*.csv` | per-image validation predictions of the 80 main-study runs |
| `stage9_*` | main study: frozen decisions, per-run and aggregated test error, comparisons (H1–H3), complexity, speed (H4) |
| `stage9b_*`, `stage9c_*` | follow-up timing: GPU JPEG decoding; H.264 video with NVDEC and TensorRT FP16 engines |
| `stage9R_SH_*`, `stage9R_Q_*` | follow-up experiments on ShanghaiTech and UCF-QNRF: frozen collapse flags, summaries, comparisons, density bins, L2 collapse study |
| `plans/revision_decisions.json` | validation-only decisions of the follow-up (L2 fix, learning rates) |
| `dataset_manifest*.csv`, `dataset_summary_*.csv`, `annotation_out_of_bounds_points.csv` | dataset inventory and the annotations removed or clipped |
| `lr_selection_validation.csv`, `protocol_selection_validation.csv`, `selected_protocol.json` | seed-0 learning-rate and schedule selection (validation data only) |
| `model_complexity.csv`, `stage9R_*_complexity_new.csv` | parameters and MACs |
| `figures/` | the paper's figures (PNG and PDF) |

`python scripts/summarise_results.py --check` recomputes the accuracy table from `test_predictions/` and checks it
against `stage9R_SH_summary.csv` and `stage9R_Q_summary.csv`.

In code and file names the follow-up experiments are called "revision" (R1a: L2 collapse study, R1b: corrected L2,
R1c: CSRNet for 400 epochs, R1d: lightweight baselines, R2: UCF-QNRF); `A2-FIX` on Part B is `A2-S100`.
