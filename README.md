# Does self-supervised pretraining help floating litter detectors generalize to new cities?

A leakage-controlled re-evaluation of SwAV pretraining for floating litter detection with Faster R-CNN (R50-C4): session-level splits, leave-one-city-out folds, a background-aware control baseline, and three external test sites. Course project, CSE 467 Pattern Recognition, Fall 2026.

<p align="center"><img src="docs/protocol.png" width="900" alt="Evaluation protocol"></p>

## Main findings

- **A new city costs a lot of accuracy.** For the ImageNet-initialized detector, AP50 on the *same* test images falls from 0.93 to 0.52 on TUD-GV and from 0.76 to 0.21 on Jakarta when that city is held out of training (gaps 0.41 and 0.55, 95% CIs 0.38–0.44 and 0.52–0.58).
- **Seeing litter-free background helps only at home.** Adding litter-free tiles as negatives raises in-domain AP50 at Oostpoort by 0.11, but at unseen sites it gives one significant gain (+0.008) against two significant losses.
- **The base paper's SwAV recipe does not transfer.** With the held-out city excluded from pretraining, SwAV (conv1–conv4 frozen) is significantly worse than the ImageNet baseline in 7 of 9 comparisons at unseen sites, by up to 0.29 AP50. Its two gains (at most 0.03) are at sites where every model stays below 0.13 AP50. In-domain on TUD-GV all three arms score 0.93, so in-domain tests cannot reveal the difference.
- **Counts do not transfer either.** With score thresholds chosen at the training sites, the ratio of predicted to annotated litter at unseen sites ranges from 0.13 to 8.0 for the ImageNet baseline.

<p align="center"><img src="docs/fig_rq2.png" width="900" alt="Change in AP50 relative to the ImageNet baseline, with 95% CIs"></p>
<p align="center"><img src="docs/fig_qual.jpg" width="900" alt="Detections of the Jakarta-trained ImageNet and SwAV models"></p>
<p align="center"><sub>Top: change in AP50 relative to the ImageNet baseline with 95% paired-bootstrap CIs (shaded rows are in-domain sites). Bottom: Jakarta-trained ImageNet and SwAV detections (pink) on a Groningen and a TUD-GV test image, with annotated litter in yellow; the images were selected as those where SwAV adds the most false positives.</sub></p>

The full paper (LaTeX source and figures) is in [`paper/`](paper/).

## Repository layout

| Path | Contents |
|---|---|
| `00_check_env.py` … `12_export_splits.py` | the pipeline, numbered in run order (`08_predict.py` only re-creates a run's predictions after an interruption) |
| `config.py`, `utils.py`, `metrics.py`, `common_torch.py` | settings and shared code (dataset readers, tiling, Faster R-CNN R50-C4, matching, AP50, counts, bootstrap) |
| `run_mvp.bat` | runs all experiments on Windows; finished runs are skipped, so it can be restarted after a crash |
| `swav_settings.json` | per-fold SwAV settings used in the paper |
| `data/splits.json`, `data/splits_by_file.csv` | the exact session-level splits used in the paper (see [`data/README.md`](data/README.md)) |
| `results/` | all result tables: per run, mean over seeds, paired comparisons, RQ1 gaps |
| `runs/<run>/config.json`, `runs/<run>/log.csv` | settings and validation curve of every run |
| `paper/` | LaTeX source, bibliography and figures |
| `docs/GUIDE.md` | detailed step-by-step guide with timings and troubleshooting |

Per-run test-set predictions are attached to the GitHub release. Datasets, tiles and model checkpoints are not stored in this repository.

## Reproducing the results

Tested on Windows 11 with one NVIDIA RTX 5060 Ti (16 GB), 16 GB RAM and PyTorch 2.15 (CUDA build). The full set of experiments takes roughly 20 hours of GPU time (about 80 minutes per detector run).

```bat
:: 1. Environment: install a CUDA build of PyTorch first (see docs/GUIDE.md), then
pip install -r requirements.txt
python 00_check_env.py

:: 2. Data
python 01_download.py
::    HCMC: download annotated_images_labels.zip from 4TU (link below) into data\raw\hcmc\_downloads, then
python 01_download.py --extract-only --sites hcmc
python 03_build_manifests.py
python 04_make_splits.py
python 05_tile.py

:: 3. Experiments: edit the venv path in run_mvp.bat, then run it.
::    2 SwAV pretrainings + 2 folds x 3 arms x 2 seeds = 12 detector runs + evaluation
run_mvp.bat

:: 4. Figures
python 10_make_figures.py
python 11_make_plots.py
```

`04_make_splits.py` is seeded and splits by recording session, so it recreates `data/splits.json`; the committed file is the one used in the paper. `11_make_plots.py` needs `pip install matplotlib`.

## Datasets

The datasets are not redistributed here. `01_download.py` fetches them from their original records; please cite them if you use this code.

| Site | Role | Images used | Source |
|---|---|---|---|
| TUD-GV (Delft) | training | 1,501 | Jia et al., [doi:10.5281/zenodo.13730228](https://doi.org/10.5281/zenodo.13730228) |
| Oostpoort (Delft) | training | 562 | [doi:10.5281/zenodo.13730298](https://doi.org/10.5281/zenodo.13730298) |
| Jakarta | training | 526 | van Lieshout et al., [doi:10.5281/zenodo.3817117](https://doi.org/10.5281/zenodo.3817117) |
| Groningen | external test | 63 | [doi:10.5281/zenodo.13730384](https://doi.org/10.5281/zenodo.13730384) |
| Amsterdam | external test | 9 | [doi:10.5281/zenodo.13730370](https://doi.org/10.5281/zenodo.13730370) |
| Ho Chi Minh City | external test | 80 of 272 | van Emmerik et al., 4TU.ResearchData, [doi:10.4121/78bb4822-7b70-4632-887a-7cacd344024e](https://doi.org/10.4121/78bb4822-7b70-4632-887a-7cacd344024e) |

Each dataset keeps its own licence; see its record.

## Deviations from the base paper

This work re-evaluates Jia et al., *Detecting floating litter in freshwater bodies with semi-supervised deep learning*, Water Research 266 (2024) 122405. Differences: splits by recording session instead of random tiles; SwAV pretrained per fold without the held-out city or any test image; about 5% of the base paper's SwAV budget and no feature queue (it collapsed in our first attempt); two seeds per configuration; a background-aware control arm. Without an ImageNet-F4 run, the SwAV comparison tests the full recipe (pretraining plus conv1–conv4 frozen), not pretraining alone.

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). The datasets and the images shown in `docs/` and `paper/` remain under their original licences.
