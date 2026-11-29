"""Step 6: cut every image into non-overlapping 224x224 tiles (as in the base paper),
clip boxes to tiles, and write data/tiles/<site>/index.json."""
import argparse
from PIL import Image
from config import (MANIFESTS, TILES, RAW, SITES, TILE, SPLITS_FILE,
                    KEEP_MIN_VISIBLE_FRAC, KEEP_MIN_TILE_FRAC, KEEP_MIN_SIDE_PX)
from utils import load_json, save_json, tqdm

Image.MAX_IMAGE_PIXELS = None


def clip_boxes(boxes, x0, y0):
    out = []
    for x1, y1, x2, y2 in boxes:
        cx1, cy1 = max(x1, x0), max(y1, y0)
        cx2, cy2 = min(x2, x0 + TILE), min(y2, y0 + TILE)
        if cx2 - cx1 < KEEP_MIN_SIDE_PX or cy2 - cy1 < KEEP_MIN_SIDE_PX:
            continue
        vis = (cx2 - cx1) * (cy2 - cy1)
        full = (x2 - x1) * (y2 - y1)
        if vis >= KEEP_MIN_VISIBLE_FRAC * full or vis >= KEEP_MIN_TILE_FRAC * TILE * TILE:
            out.append([round(cx1 - x0, 1), round(cy1 - y0, 1), round(cx2 - x0, 1), round(cy2 - y0, 1)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="*", default=SITES)
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()
    splits = load_json(SPLITS_FILE)
    print(f"{'site':10s} {'images':>7s} {'tiles':>8s} {'litter tiles':>12s} {'tile boxes':>10s}")
    for site in args.sites:
        mf = MANIFESTS / f"{site}.json"
        if not mf.exists():
            continue
        man = load_json(mf)
        out_dir = TILES / site
        out_dir.mkdir(parents=True, exist_ok=True)
        index = []
        for r in tqdm(man["images"], desc=site):
            split = splits[site][str(r["idx"])]
            if split == "unused":
                continue
            nx, ny = r["width"] // TILE, r["height"] // TILE
            names = [f"{r['idx']:05d}_{j:02d}_{i:02d}.jpg" for j in range(ny) for i in range(nx)]
            need = any(not (out_dir / n).exists() for n in names)
            im = Image.open(RAW / r["path"]).convert("RGB") if need else None
            for j in range(ny):
                for i in range(nx):
                    x0, y0 = i * TILE, j * TILE
                    name = f"{r['idx']:05d}_{j:02d}_{i:02d}.jpg"
                    if im is not None and not (out_dir / name).exists():
                        im.crop((x0, y0, x0 + TILE, y0 + TILE)).save(out_dir / name, quality=args.quality)
                    index.append({"file": f"{site}/{name}", "site": site, "image": r["idx"],
                                  "split": split, "boxes": clip_boxes(r["boxes"], x0, y0)})
            if im is not None:
                im.close()
        save_json(index, out_dir / "index.json")
        lt = sum(1 for t in index if t["boxes"])
        print(f"{site:10s} {len(man['images']):7d} {len(index):8d} {lt:12d} {sum(len(t['boxes']) for t in index):10d}")
    print("\nCompare with base paper Tables 2 and 4. Next: sanity run (README step 7).")


if __name__ == "__main__":
    main()
