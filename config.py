"""Central settings for the cross-site floating litter project.
Edit READERS after running 02_inspect.py (see README, step 4)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"            # downloaded + extracted datasets, one folder per site
MANIFESTS = DATA / "manifests"  # one JSON per site: images, boxes (pixels), groups
TILES = DATA / "tiles"        # 224x224 tiles + index.json per site
SPLITS_FILE = DATA / "splits.json"
RUNS = ROOT / "runs"          # checkpoints, logs, predictions
RESULTS = ROOT / "results"    # CSV tables for the paper

TILE = 224                    # same tile size as the base paper (Jia et al., 2024)

# Zenodo record ids (from the proposal / base paper data statement)
ZENODO = {
    "tudgv": 13730228,
    "oostpoort": 13730298,
    "amsterdam": 13730370,
    "groningen": 13730384,
    "jakarta": 3817117,       # van Lieshout et al. (2020) code+data archive: CHECK CONTENTS
}
HCMC_URL = "https://doi.org/10.4121/78bb4822-7b70-4632-887a-7cacd344024e"  # 4TU, manual download

SITES = ["tudgv", "oostpoort", "jakarta", "groningen", "amsterdam", "hcmc"]
TRAIN_SITES = ["tudgv", "oostpoort", "jakarta"]
EXTERNAL_SITES = ["groningen", "amsterdam", "hcmc"]

# Leave-one-city-out folds. "all" is only for the sanity check against the paper.
FOLDS = {
    "delft":   {"train": ["tudgv", "oostpoort"], "heldout": ["jakarta"]},
    "jakarta": {"train": ["jakarta"], "heldout": ["tudgv", "oostpoort"]},
    "all":     {"train": ["tudgv", "oostpoort", "jakarta"], "heldout": []},
}

SPLIT_FRACTIONS = {"train": 0.7, "val": 0.1, "test": 0.2}  # by recording group, training sites only
SPLIT_SEED = 0
BLOCK_SIZE = 25   # fallback grouping: blocks of 25 consecutive filenames when no date is available

# How each site stores its boxes (confirmed with 02_inspect.py on 2026-11-28):
# "yolo" = txt "class cx cy w h" normalised; "csv" = TF-style csv (filename,xmin,ymin,xmax,ymax)
READERS = {
    "tudgv": "yolo",
    "oostpoort": "yolo",
    "groningen": "yolo",
    "amsterdam": "yolo",
    "hcmc": "yolo",
    "jakarta": "csv",
}

# Only use images under this sub-folder (the Jakarta archive also contains code/demo images)
IMAGE_SUBDIR = {"jakarta": "object_detection/images"}

# Which class ids count as litter. HCMC classes.txt: 0 = free-floating litter, 1 = water hyacinth
# (vegetation, NOT litter), 2 = litter entangled in hyacinth. All other sites have one class (0).
KEEP_CLASSES = {"hcmc": [0, 2]}

# Optional cap on external test images to save prediction time (0 = use all).
# HCMC has 272 annotated images (the base paper used 27) -> ~85k tiles per prediction pass.
EXTERNAL_MAX_IMAGES = {"hcmc": 80}

# Tile box rule: keep the clipped part of a box if it keeps >= 40% of the box's area,
# or if it covers >= 25% of the tile (large items split across tiles). Report this in the paper.
KEEP_MIN_VISIBLE_FRAC = 0.40
KEEP_MIN_TILE_FRAC = 0.25
KEEP_MIN_SIDE_PX = 4
