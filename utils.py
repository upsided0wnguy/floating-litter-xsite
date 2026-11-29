import json, math
from pathlib import Path

try:
    from tqdm import tqdm  # optional
except ImportError:  # minimal fallback
    def tqdm(it, **kw):
        return it

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    tmp.replace(path)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_images(root):
    root = Path(root)
    out = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXT and "__MACOSX" not in p.parts and "_downloads" not in p.parts:
            out.append(p)
    return sorted(out)


def iou_matrix(a, b):
    """a: (N,4), b: (M,4) lists/arrays of x1,y1,x2,y2 -> (N,M) IoU (numpy)."""
    import numpy as np
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def load_tile_index(site):
    from config import TILES
    return load_json(TILES / site / "index.json")


def select_tiles(sites, splits, with_litter=None):
    """Return tile entries for given sites/splits. with_litter: None=all, True/False filter."""
    out = []
    for s in sites:
        for t in load_tile_index(s):
            if t["split"] not in splits:
                continue
            has = len(t["boxes"]) > 0
            if with_litter is None or has == with_litter:
                out.append(t)
    return out
