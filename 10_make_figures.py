"""Step 11 (after 09_evaluate.py): example images for the paper. Needs only Pillow and numpy.

  paper_figs/fig_sites.jpg   one test image per site with its annotated litter boxes (yellow)
  paper_figs/fig_qual.jpg    detections (pink) of the Jakarta-trained ImageNet and SwAV models (seed 0)
                             on one Groningen and one TUD-GV test image, at each model's own
                             source-validation threshold; annotated litter (yellow) in the first panel
  paper_figs/figure_info.txt which images were chosen and the counts behind them

Usage:  python 10_make_figures.py
Then upload fig_sites.jpg and fig_qual.jpg to the root of the Overleaf project."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from config import MANIFESTS, RAW, SPLITS_FILE, RUNS, RESULTS, ROOT, TILE
from utils import load_json, load_tile_index, iou_matrix

Image.MAX_IMAGE_PIXELS = None
OUT = ROOT / "paper_figs"
PANEL_W, PANEL_H, GAP = 600, 450, 12     # 4:3 panels, white gaps
GT_COL = (255, 214, 0)                   # annotated litter
DET_COL = (255, 40, 170)                 # detections above the threshold
LW = 5                                   # box line width in panel pixels
SITES = ["tudgv", "oostpoort", "jakarta", "groningen", "amsterdam", "hcmc"]
QUAL_RUNS = ["jakarta_imagenet_F2_c4_s0", "jakarta_swav_F4_c4_s0"]
QUAL_SITES = ["groningen", "tudgv"]


def test_images(site):
    man = load_json(MANIFESTS / f"{site}.json")["images"]
    split = load_json(SPLITS_FILE)[site]
    return [r for r in man if split.get(str(r["idx"])) == "test"]


def typical(images, prefer=None):
    """Test image whose number of annotated items is closest to the site's median (ties: lowest index)."""
    cand = [r for r in images if len(r["boxes"]) >= 3] or [r for r in images if r["boxes"]] or images
    if prefer:
        cand = [r for r in cand if r.get("subsite") == prefer] or cand
    counts = sorted(len(r["boxes"]) for r in cand)
    med = counts[len(counts) // 2]
    return min(cand, key=lambda r: (abs(len(r["boxes"]) - med), r["idx"]))


def crop_window(w, h, boxes):
    """Largest 4:3 window of the image, centred on the median litter position."""
    aspect = PANEL_W / PANEL_H
    cw, ch = (round(h * aspect), h) if w / h > aspect else (w, round(w / aspect))
    if boxes:
        cx = float(np.median([(b[0] + b[2]) / 2 for b in boxes]))
        cy = float(np.median([(b[1] + b[3]) / 2 for b in boxes]))
    else:
        cx, cy = w / 2, h / 2
    x0 = int(min(max(cx - cw / 2, 0), w - cw))
    y0 = int(min(max(cy - ch / 2, 0), h - ch))
    return x0, y0, cw, ch


def panel(img, win, boxes, color):
    x0, y0, cw, ch = win
    p = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((PANEL_W, PANEL_H), Image.LANCZOS)
    s = PANEL_W / cw
    d = ImageDraw.Draw(p)
    for b in boxes:
        x1, y1, x2, y2 = [(v - o) * s for v, o in zip(b[:4], (x0, y0, x0, y0))]
        if x2 < 0 or y2 < 0 or x1 > PANEL_W or y1 > PANEL_H:
            continue
        d.rectangle([x1 - LW, y1 - LW, x2 + LW, y2 + LW], outline=(0, 0, 0), width=1)   # thin dark edge for contrast
        d.rectangle([x1 - LW + 1, y1 - LW + 1, x2 + LW - 1, y2 + LW - 1], outline=color, width=LW)
    return p


def strip(panels, breaks=()):
    """Panels side by side; a wider gap before every index in `breaks`."""
    widths = [GAP * (3 if i in breaks else 1) if i else 0 for i in range(len(panels))]
    W = PANEL_W * len(panels) + sum(widths)
    canvas = Image.new("RGB", (W, PANEL_H), (255, 255, 255))
    x = 0
    for p, g in zip(panels, widths):
        x += g
        canvas.paste(p, (x, 0))
        x += PANEL_W
    return canvas


def thresholds():
    with open(RESULTS / "per_run.csv", newline="") as f:
        return {r["run"]: float(r["threshold"]) for r in csv.DictReader(f)}


def image_dets(preds, tiles, thr):
    """Detections above thr for one image, in image coordinates, plus the number of false positives
    (greedy matching per tile at IoU >= 0.5 against the tile-level annotations, as in the evaluation)."""
    dets, fp = [], 0
    for t in tiles:
        p = sorted([b for b in preds.get(t["file"], []) if b[4] >= thr], key=lambda b: -b[4])
        j, i = map(int, Path(t["file"]).stem.split("_")[1:3])
        ox, oy = i * TILE, j * TILE
        dets += [[b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy] for b in p]
        if not p:
            continue
        iou = iou_matrix([b[:4] for b in p], t["boxes"])
        used = set()
        for k in range(len(p)):
            best, bj = 0.5, None
            for g in range(iou.shape[1]):
                if g not in used and iou[k, g] >= best:
                    best, bj = iou[k, g], g
            if bj is None:
                fp += 1
            else:
                used.add(bj)
    return dets, fp


def main():
    OUT.mkdir(exist_ok=True)
    info = []
    # ---- figure: one typical test image per site ----
    panels = []
    for site in SITES:
        r = typical(test_images(site), prefer="bridge" if site == "hcmc" else None)
        img = Image.open(RAW / r["path"]).convert("RGB")
        panels.append(panel(img, crop_window(*img.size, r["boxes"]), r["boxes"], GT_COL))
        info.append(f"sites  {site:10s} {r['path']}  ({len(r['boxes'])} annotated items, {img.size[0]}x{img.size[1]} px)")
    strip(panels).save(OUT / "fig_sites.jpg", quality=92, subsampling=0)
    print("wrote", OUT / "fig_sites.jpg")

    # ---- figure: ImageNet vs SwAV detections, both trained on Jakarta ----
    thr = thresholds()
    if not all((RUNS / run / "preds").exists() and run in thr for run in QUAL_RUNS):
        print("skipping fig_qual.jpg: predictions or results/per_run.csv missing for", QUAL_RUNS)
    else:
        panels = []
        for site in QUAL_SITES:
            preds = [load_json(RUNS / run / "preds" / f"{site}_test.json") for run in QUAL_RUNS]
            by_img = {}
            for t in load_tile_index(site):
                if t["split"] == "test":
                    by_img.setdefault(t["image"], []).append(t)
            best = None
            for r in test_images(site):
                if not r["boxes"] or r["idx"] not in by_img:
                    continue
                res = [image_dets(p, by_img[r["idx"]], thr[run]) for p, run in zip(preds, QUAL_RUNS)]
                key = (res[1][1] - res[0][1], -r["idx"])      # largest difference in false positives
                if best is None or key > best[0]:
                    best = (key, r, res)
            _, r, res = best
            img = Image.open(RAW / r["path"]).convert("RGB")
            win = crop_window(*img.size, r["boxes"])
            panels += [panel(img, win, r["boxes"], GT_COL)] + [panel(img, win, d, DET_COL) for d, _ in res]
            info.append(f"qual   {site:10s} {r['path']}  annotated {len(r['boxes'])} | " + " | ".join(
                f"{run}: {len(d)} detections, {fp} false positives (thr {thr[run]:.3f})" for run, (d, fp) in zip(QUAL_RUNS, res)))
        strip(panels, breaks=(3,)).save(OUT / "fig_qual.jpg", quality=92, subsampling=0)
        print("wrote", OUT / "fig_qual.jpg")
    (OUT / "figure_info.txt").write_text("\n".join(info) + "\n")
    print("\n".join(info))


if __name__ == "__main__":
    main()
