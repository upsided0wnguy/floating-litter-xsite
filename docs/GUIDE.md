# Cross-site floating litter detection: step-by-step guide

CSE 467 Pattern Recognition, Fall 2026. This folder contains everything from downloading the data to the result tables for the paper.

## What the MVP answers

| RQ | Question | Where the answer appears |
|---|---|---|
| RQ1 | How much does accuracy drop on a city the model never saw, compared with the same test images when that city was in training? | `results/rq1_gap.csv` |
| RQ2 | Does SwAV pretraining still beat ImageNet when SwAV never saw the test city, and when the ImageNet baseline also sees litter-free tiles? | `results/comparisons.csv` |
| RQ3 | Do per-image counts agree with the annotations (MAE, bias, CCC), and do false positives and misses cancel out? | `count_*` columns in `results/summary.csv` |

**Design.** Two leave-one-city-out folds: train on Delft (TUD-GV + Oostpoort) and test on Jakarta, then train on Jakarta and test on Delft. Groningen, Amsterdam and Ho Chi Minh City are external checks for every model. There are three arms × 2 seeds per fold, all using Faster R-CNN R50-C4 on 224×224 tiles, as in the base paper:

| Arm | Initialisation | Fine-tuning data | Freezing |
|---|---|---|---|
| `imagenet` | ImageNet | litter tiles only (the base paper's baseline) | F2 |
| `imagenet_neg` | ImageNet | litter tiles + the same number of litter-free tiles | F2 |
| `swav` | SwAV, pretrained **per fold** on that fold's training city only | litter tiles only | F4 |

Images are split into train/val/test **by recording group** (by date where one is available, otherwise by blocks of 25 consecutive frames), so near-duplicate frames never cross between splits.

---

## Folder layout

```
C:\ML_Workspace\litter_xsite\
  config.py            all paths and settings (edit READERS after step 3)
  00_check_env.py ... 09_evaluate.py   run in order
  run_mvp.bat          runs the whole experiment matrix (step 9)
  data\raw\<site>\     downloaded datasets
  data\manifests\      one JSON per site (images, boxes, groups)
  data\tiles\<site>\   224x224 tiles + index.json
  runs\<run name>\     checkpoints, logs, predictions
  results\             CSV tables for the paper
```

---

## Step 0 — Before you start

1. **NVIDIA driver:** install the latest Game Ready or Studio driver from nvidia.com. The RTX 5060 Ti (Blackwell) needs the 570 series or newer.
2. **Disk:** keep about 40 GB free on an SSD (raw data ~3 GB, tiles ~10–15 GB, checkpoints ~10 GB).
3. **Power settings:** set Windows Settings → System → Power → Screen and sleep → "Never" while training. Sleep kills long runs.
4. **Python version:** check it with `C:\ML_Workspace\venv\Scripts\python --version`. Python 3.10–3.12 is safest.
5. **Warning about your central venv:** step 1 upgrades PyTorch inside `C:\ML_Workspace\venv`. Other projects in that venv will also get the new PyTorch. If any of them need an old version, create a separate venv for this project instead (`python -m venv C:\ML_Workspace\venvs\litter`) and use it everywhere below.

## Step 1 — Install

Open **Command Prompt** (not PowerShell, to avoid activation-policy problems):

```bat
cd /d C:\ML_Workspace\litter_xsite
C:\ML_Workspace\venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python 00_check_env.py
```

`00_check_env.py` must end with "All good". If it says there are no `sm_120` kernels, your PyTorch build is too old for the 5060 Ti: rerun the `pip install` line. If pytorch.org lists a newer CUDA index (for example `cu129`), that one also works.

## Step 2 — Download the datasets

```bat
python 01_download.py
```

This downloads the five Zenodo records (TUD-GV, Oostpoort, Amsterdam, Groningen, Jakarta) into `data\raw\<site>\_downloads` and extracts them.

**Ho Chi Minh City is on 4TU and must be downloaded manually.**

1. Open https://doi.org/10.4121/78bb4822-7b70-4632-887a-7cacd344024e
2. Download the files.
3. Put the zip(s) in `data\raw\hcmc\_downloads\`.
4. Run `python 01_download.py --extract-only --sites`

## Step 3 — Inspect the data

`python 02_inspect.py` writes `data\inspect_report.txt`. Formats confirmed and already set in `config.py`:

| Site | Format | Notes |
|---|---|---|
| TUD-GV, Oostpoort, Groningen, Amsterdam | YOLO txt, one class | File names carry the session (`exp11_...`, `Oos_exp12_...`, `image_20221123_...`) |
| Jakarta | TF-style CSV (`train_labels.csv`, `test_labels.csv`) inside the code archive | Only images under `object_detection/images` are used; file names carry location and date |
| Ho Chi Minh City | YOLO txt, **3 classes** | 0 = free-floating litter, 1 = water hyacinth (**dropped, not litter**), 2 = entangled litter (kept). 272 annotated images (the paper used 27), drone (`DJI_*`) and bridge cameras |

## Step 4 — Build manifests

```bat
python 03_build_manifests.py
```

For each site this prints: images, boxes, images without boxes, the number of recording groups and how they were made (`date` or `filename-block`), and box sizes in pixels.

- Compare the box counts with the dataset records: TUD-GV 8,181, Oostpoort 1,014, Groningen 383, Amsterdam 134.
- **Copy the group method and box-size numbers into your paper.** Object size differs a lot between sites (camera heights from 1–2 m in Amsterdam to 7–18 m in Ho Chi Minh City), and that helps explain RQ1.

## Step 5 — Split by recording group

```bat
python 04_make_splits.py
```

This splits the training sites 70/10/20 into train/val/test by group. External sites are test-only. If you see "only N groups — splits will be coarse", tell Claude; `BLOCK_SIZE` in `config.py` can be changed.

## Step 6 — Cut tiles

```bat
python 05_tile.py
```

This cuts non-overlapping 224×224 tiles and clips the boxes to each tile. A clipped box is kept if it keeps ≥40% of its area or covers ≥25% of the tile; report this rule in the paper. It takes a while; if interrupted, rerun it and existing tiles are skipped.

Compare the printed tile counts with base paper Tables 2 and 4. For example, the paper got 44,188 tiles from TUD-GV and 71,445 from Oostpoort. Your box counts will not match exactly (the paper's tiling rule is not published), so call your baseline "comparable", not "an exact reproduction".

## Step 7 — Sanity run and timing (do this before anything long)

```bat
python 07_train_detector.py --fold all --arm imagenet --seed 0
python 09_evaluate.py
```

This trains the base paper's baseline (Baseline-F2) on all three training sites.

1. **Check correctness.** In `results\summary.csv`, look at the `fold=all` rows for the external sites. The paper's Baseline-F2 AP50 was about **0.46 Amsterdam, 0.31 Groningen, 0.09 Ho Chi Minh City** (Fig. 7). Ho Chi Minh City is only a rough check, because you test on 272 images and the paper used 27. You should be in the same range. Your numbers will differ because of the leak-free split and different tile counts. If you are far off (for example below 0.05 everywhere), stop and debug before going on.
2. **Check timing.** The console prints an ETA. The paper's runs use 5,000 iterations (`--iters 5000`, set in `run_mvp.bat`; the script default is 8,000), batch 8, tiles upscaled to 800 px. On an RTX 5060 Ti 16 GB one run takes about 80 minutes including predictions.
   - Under ~1.5 h per run: keep the defaults.
   - Too slow: use `--min-size 512` (about 2× faster) **for every run**. Changing settings between runs breaks the comparison.
   - Out of memory: add `--batch-size 4 --lr 0.005`.

## Step 8 — SwAV pretraining (once per fold)

```bat
python 06_swav_pretrain.py --fold delft
python 06_swav_pretrain.py --fold jakarta
```

Settings come from `swav_settings.json`: Delft uses 40,000 litter-free tiles × 15 epochs, Jakarta all 10,376 tiles × 60 epochs, batch 64, feature queue off. Both folds see about 0.6M tile views, about 5% of the base paper's budget.

- Each fold uses only that fold's training city, and only train/val images. The held-out city and every test image are never seen, which removes the pretraining leak in the base paper's design.
- Like the paper, it starts from ImageNet weights (SwAV-FTAL), uses litter-free tiles, and makes 2×224 + 6×96 crops per tile.
- It prints an ETA and saves a checkpoint every epoch. If it stops, run the same command again to resume.
- Taking far too long: use `--max-tiles 60000` (and report it).
- The feature queue is off: in our first attempt, starting it after 15 epochs made the loss jump to ln(3000) ≈ 8.006 (SwAV's collapse mode) in both folds. The script keeps the lowest-loss epoch and stops if the loss collapses.
- **Expected time:** the paper needed ~12 min/epoch on a V100. Your 6-core CPU makes the crops, so it may be the bottleneck. Watch the ETA during the first epoch.

## Step 9 — Main experiments

Double-click `run_mvp.bat`, or run it from Command Prompt. It runs both SwAV pretrainings (they resume or skip if already done), then 2 folds × 3 arms × 2 seeds = **12 detector runs**, then the evaluation.

If anything fails, fix it and run the batch file again: finished runs are skipped (`done.flag`), and SwAV resumes from its last epoch. Each run saves `runs\<name>\log.csv` (loss and validation AP50 over time) and predictions for every test set.

## Step 10 — Results and what they mean

```bat
python 09_evaluate.py
```

| File | Contents | Used for |
|---|---|---|
| `per_run.csv` | every run × test site: AP50, precision/recall/F1 at the threshold chosen on validation, false positives on empty tiles, count metrics | appendix |
| `summary.csv` | mean ± SD over seeds | main results table |
| `comparisons.csv` | paired differences between arms (dAP50, dF1, dcount_MAE) with 95% CI | **RQ2** |
| `rq1_gap.csv` | the same test images: in-domain model vs model that never saw the city | **RQ1** |
| `count_*` columns | MAE, bias, Pearson r, Lin's CCC, predicted/true ratio per image | **RQ3** |

**How to read RQ2:**
- If `swav-F4 − imagenet-F2` is positive but `swav-F4 − imagenet_neg-F2` is near zero, SwAV's advantage was mostly "having seen litter-free background", not self-supervised learning.
- If both are positive and their confidence intervals exclude 0, the base paper's claim holds under a stricter test.
- Both outcomes are publishable findings.

**Confidence intervals** come from resampling source images (not tiles) 500 times and averaging over seeds. With Amsterdam's 9 images they will be wide; say so instead of hiding it.

**The score threshold** for precision/recall/F1 and counts is the best-F1 threshold on the **training sites' validation split**. It is never tuned on a test site, so the external results are truly zero-shot.

## Step 11 — Writing the paper

Report these method details (reviewers and your teacher will look for them):
- the grouping method per site and the group counts (step 4)
- the tile size and box-clipping rule (step 6)
- R50-C4, the freezing setting per arm, 5,000 iterations at batch 8, lr 0.01 with warm-up, fp16 mixed precision, best checkpoint by validation AP50
- SwAV: per-fold pretraining without the queue (it collapsed), Delft 40,000 tiles x 15 epochs, Jakarta 10,376 tiles x 60 epochs, 3,000 prototypes, lowest-loss epoch kept
- the threshold rule and the bootstrap over images
- deviations from the base paper: leak-free splits, per-fold SwAV, fewer SwAV epochs, a different box count after tiling

## Step 12 — Image figures for the paper

```bat
python 10_make_figures.py
```

Needs only Pillow and numpy (already installed). It writes to `paper_figs\`:
- `fig_sites.jpg`: one test image per site with its annotated litter (the image whose item count is closest to the site median)
- `fig_qual.jpg`: detections of the Jakarta-trained ImageNet and SwAV models (seed 0) on a Groningen and a TUD-GV test image
- `figure_info.txt`: which images were chosen, with detection and false-positive counts

Upload `fig_sites.jpg` and `fig_qual.jpg` to the root of the Overleaf project. Until they are uploaded, the paper shows a red box in their place. The result plots (`fig_rq1.pdf`, `fig_rq2.pdf`) come with the paper.

**Optional extras if you have time** (in order of value): a matched-freezing arm (`--arm swav --freeze F2`, compared with `imagenet F2`), 2 more seeds, the TUD-HCMC test set (Zenodo 17387612), and RetinaNet as a second detector.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA error: no kernel image is available` | Old PyTorch build: redo step 1 with the cu128 index |
| `CUDA out of memory` (detector) | `--batch-size 4 --lr 0.005`, or `--min-size 512` for all runs |
| `CUDA out of memory` (SwAV) | `--batch-size 64` |
| DataLoader hangs or crashes on Windows | add `--workers 0` (slower but always works) |
| `weight mismatch` when loading SwAV | step 8 did not finish: check that `runs\swav_<fold>\backbone_final.pth` exists |
| `ValueError: values >1, not normalised YOLO` | that site is not YOLO-normalised: send the inspect report to Claude |
| PC slept or rebooted mid-run | rerun the same command or `run_mvp.bat`: SwAV resumes; a detector run restarts from the beginning |
| RAM full (16 GB) | close the browser; use fewer `--workers` |
| Predicting Ho Chi Minh City takes too long (~85k tiles) | set `EXTERNAL_MAX_IMAGES = {"hcmc": 80}` in `config.py`, then rerun steps 5–6 **before** the main runs |
