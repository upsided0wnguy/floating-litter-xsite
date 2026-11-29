"""Step 13 (optional): write data/splits_by_file.csv, the splits used in the paper listed by file name.
Columns: site, image (path inside the extracted dataset), group (recording session), subsite, split.
It contains no annotations, so it can be shared without redistributing the datasets.
Usage: python 12_export_splits.py"""
import csv
from config import MANIFESTS, SPLITS_FILE, DATA, SITES
from utils import load_json


def main():
    splits = load_json(SPLITS_FILE)
    rows = []
    for site in SITES:
        mf = MANIFESTS / f"{site}.json"
        if not mf.exists():
            print(f"  skip {site}: no manifest")
            continue
        for r in load_json(mf)["images"]:
            rows.append([site, r["path"], r.get("group", ""), r.get("subsite") or "",
                         splits.get(site, {}).get(str(r["idx"]), "")])
    out = DATA / "splits_by_file.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["site", "image", "group", "subsite", "split"])
        w.writerows(rows)
    counts = {}
    for row in rows:
        counts[(row[0], row[4])] = counts.get((row[0], row[4]), 0) + 1
    print(f"wrote {out} ({len(rows)} images)")
    for site in SITES:
        parts = [f"{sp} {counts[(site, sp)]}" for sp in ("train", "val", "test", "unused") if (site, sp) in counts]
        if parts:
            print(f"  {site:10s} " + ", ".join(parts))


if __name__ == "__main__":
    main()
