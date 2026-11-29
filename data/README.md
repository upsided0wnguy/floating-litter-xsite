# Data folder

Only the split files are stored in git. The scripts create everything else after you download the datasets.

| Path | Made by | In git |
|---|---|---|
| `raw/<site>/` | `01_download.py` | no: download from the original records (see the main README) |
| `manifests/<site>.json` | `03_build_manifests.py` | no: contains the original annotations |
| `splits.json` | `04_make_splits.py` | **yes**: the exact splits used in the paper |
| `splits_by_file.csv` | `12_export_splits.py` | **yes**: the same splits, listed by file name |
| `tiles/<site>/` | `05_tile.py` | no |

**How the splits were made.** Training-site images (TUD-GV, Oostpoort, Jakarta) are grouped by recording session: the experiment number for TUD-GV and Oostpoort, and camera location plus date for Jakarta. Whole sessions are then assigned 70/10/20 to train/val/test (seed 0), so frames from one session never end up on both sides. The external sites (Groningen, Amsterdam, HCMC) are test-only. For HCMC, 80 of the 272 annotated images are used, sampled separately from the bridge-camera and UAV images; the rest are marked `unused`.

**Formats.**
- `splits.json`: `{site: {image index: "train" | "val" | "test" | "unused"}}`. The image index is the position in `manifests/<site>.json`, which `03_build_manifests.py` builds in sorted file order.
- `splits_by_file.csv`: `site, image, group, subsite, split`. `image` is the path inside the extracted dataset and `group` the recording session. `subsite` is the camera type for HCMC (`bridge` or `uav`) and the experiment, camera location or folder for the other sites.
