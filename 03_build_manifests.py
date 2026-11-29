"""Step 4: read each site's images + boxes into one manifest per site (pixel x1,y1,x2,y2),
and assign every image a recording group (date or block of consecutive frames) for leak-free splits."""
import argparse, csv, collections, re, statistics
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
from config import RAW, MANIFESTS, SITES, READERS, BLOCK_SIZE, IMAGE_SUBDIR, KEEP_CLASSES
from utils import find_images, save_json

Image.MAX_IMAGE_PIXELS = None


# ---------------- annotation readers ----------------
def read_yolo(root, imgs, keep=None):
    labels = {}
    dup = 0
    for t in root.rglob("*.txt"):
        if t.name.lower() == "classes.txt" or "_downloads" in t.parts:
            continue
        if t.stem in labels:
            dup += 1
        labels[t.stem] = t
    if dup:
        print(f"  WARNING: {dup} duplicate label stems")
    out, missing, skipped = {}, 0, 0
    for im in imgs:
        w, h = image_size(im)
        t = labels.get(im.stem)
        boxes = []
        if t is None:
            missing += 1
        else:
            for line in t.read_text().split("\n"):
                v = line.split()
                if len(v) < 5:
                    continue
                if keep is not None and int(float(v[0])) not in keep:
                    skipped += 1
                    continue
                cx, cy, bw, bh = map(float, v[1:5])
                if max(cx, cy, bw, bh) > 1.5:
                    raise ValueError(f"{t}: values >1, not normalised YOLO. Tell Claude the format: {line}")
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        out[im] = (w, h, boxes)
    if missing:
        print(f"  NOTE: {missing} images have no label file (treated as litter-free)")
    if skipped:
        print(f"  NOTE: {skipped} boxes of non-litter classes dropped (keep={sorted(keep)})")
    return out


def read_voc(root, imgs, keep=None):
    xmls = {x.stem: x for x in root.rglob("*.xml") if "_downloads" not in x.parts}
    out, missing = {}, 0
    for im in imgs:
        w, h = image_size(im)
        boxes = []
        x = xmls.get(im.stem)
        if x is None:
            missing += 1
        else:
            for obj in ET.parse(x).getroot().iter("object"):
                bb = obj.find("bndbox")
                boxes.append([float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
        out[im] = (w, h, boxes)
    if missing:
        print(f"  NOTE: {missing} images have no xml (treated as litter-free)")
    return out


def read_csv(root, imgs, keep=None):
    by_name = collections.defaultdict(list)
    for c in root.rglob("*.csv"):
        with open(c, newline="", encoding="utf-8", errors="replace") as f:
            rd = csv.DictReader(f)
            if not rd.fieldnames or not {"filename", "xmin", "ymin", "xmax", "ymax"} <= set(rd.fieldnames):
                continue
            for r in rd:
                by_name[Path(r["filename"]).name].append([float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")])
    out = {}
    for im in imgs:
        w, h = image_size(im)
        out[im] = (w, h, by_name.get(im.name, []))
    listed = sum(1 for im in imgs if im.name in by_name)
    print(f"  csv: {len(by_name)} images listed, {listed} found on disk, "
          f"{len(imgs) - listed} images on disk without boxes (treated as litter-free)")
    return out


READ = {"yolo": read_yolo, "voc": read_voc, "csv": read_csv}


def image_size(p):
    with Image.open(p) as im:
        return im.size


# ---------------- recording groups ----------------
def exif_date(p):
    try:
        with Image.open(p) as im:
            ex = im.getexif()
            d = ex.get_ifd(0x8769).get(36867) or ex.get(306)
            return d[:10].replace(":", "-") if d else None
    except Exception:
        return None


def xlsx_dates(root):
    """Best effort: read any spreadsheet with an image-name column and a date column (e.g. Oostpoort)."""
    try:
        import openpyxl
    except ImportError:
        return {}
    out = {}
    for x in root.rglob("*.xlsx"):
        try:
            ws = openpyxl.load_workbook(x, read_only=True, data_only=True).active
            rows = ws.iter_rows(values_only=True)
            head = [str(h).lower() if h is not None else "" for h in next(rows)]
            ni = next((i for i, h in enumerate(head) if any(k in h for k in ("image", "name", "file"))), None)
            di = next((i for i, h in enumerate(head) if "date" in h), None)
            if ni is None or di is None:
                continue
            for r in rows:
                if r[ni] and r[di]:
                    out[Path(str(r[ni])).stem] = str(r[di])[:10]
            print(f"  dates from spreadsheet {x.name}: {len(out)} rows")
        except Exception as e:
            print(f"  could not read {x.name}: {e}")
    return out


def name_group(site, im):
    """(group, subsite) from the file name, or None. Groups = recording sessions."""
    n = im.stem
    m = re.search(r"exp(\d+)", n, re.I)                        # TUD-GV 'exp11_102', Oostpoort 'Oos_exp12_pic15'
    if m and site in ("tudgv", "oostpoort"):
        return f"exp{int(m.group(1))}", f"exp{int(m.group(1))}"
    m = re.match(r"(.+?_Location_\d+)_(\d{4}-\d{2}-\d{2})", n)  # Jakarta 'Grogol_Location_1_2018-05-02 ...'
    if m:
        return f"{m.group(1)}|{m.group(2)}", m.group(1)
    m = re.match(r"image_(\d{8})_(\d{2})", n)                  # Groningen 'image_20221123_104118_01'
    if m:
        return f"{m.group(1)}-{m.group(2)}h", "groningen"
    return None


def assign_groups(site, root, imgs):
    sheet = xlsx_dates(root)
    method = collections.Counter()
    groups, subsites = {}, {}
    by_parent = collections.defaultdict(list)
    for im in imgs:
        by_parent[im.parent].append(im)
    for parent, lst in by_parent.items():
        rel = str(parent.relative_to(root)).replace("\\", "/")
        for i, im in enumerate(sorted(lst, key=lambda q: q.name)):
            sub = rel
            if site == "hcmc":   # DJI_* = drone (UAV); others = bridge-mounted cameras
                sub = "uav" if im.name.upper().startswith("DJI") else "bridge"
            ng = name_group(site, im)
            if ng:
                groups[im], sub = ng[0], ng[1] if site != "hcmc" else sub
                method["file-name"] += 1
            else:
                d = sheet.get(im.stem) or exif_date(im)
                if d:
                    groups[im] = f"{sub}|date:{d}"
                    method["date"] += 1
                else:
                    groups[im] = f"{sub}|block:{i // BLOCK_SIZE}"
                    method["filename-block"] += 1
            subsites[im] = sub
    return groups, subsites, dict(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="*", default=SITES)
    args = ap.parse_args()
    for site in args.sites:
        root = RAW / site
        print(f"\n== {site} (reader: {READERS[site]})")
        if not root.exists():
            print("  skipped: not downloaded")
            continue
        imgs = find_images(root)
        if site in IMAGE_SUBDIR:
            sub = IMAGE_SUBDIR[site].lower()
            imgs = [i for i in imgs if sub in str(i.relative_to(root)).replace("\\", "/").lower()]
            print(f"  using only images under '{IMAGE_SUBDIR[site]}': {len(imgs)}")
        keep = set(KEEP_CLASSES[site]) if site in KEEP_CLASSES else None
        ann = READ[READERS[site]](root, imgs, keep)
        groups, subsites, method = assign_groups(site, root, imgs)
        records, sizes = [], []
        for k, im in enumerate(imgs):
            w, h, boxes = ann[im]
            clean = []
            for b in boxes:
                x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])
                if x2 - x1 >= 1 and y2 - y1 >= 1:
                    clean.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
                    sizes.append(((x2 - x1) * (y2 - y1)) ** 0.5)
            records.append({"idx": k, "path": str(im.relative_to(RAW)).replace("\\", "/"),
                            "width": w, "height": h, "boxes": clean, "group": groups[im],
                            "subsite": subsites[im]})
        nb = sum(len(r["boxes"]) for r in records)
        print(f"  images: {len(records)} | boxes: {nb} | images without boxes: {sum(1 for r in records if not r['boxes'])}")
        print(f"  groups: {len(set(groups.values()))} ({method}); subsites: {dict(collections.Counter(subsites.values()))}")
        if sizes:
            print(f"  box size sqrt(area) px: median {statistics.median(sizes):.0f}, "
                  f"10-90%: {sorted(sizes)[len(sizes)//10]:.0f}-{sorted(sizes)[9*len(sizes)//10]:.0f}")
        save_json({"site": site, "group_method": method, "images": records}, MANIFESTS / f"{site}.json")
    print("\nNext: python 04_make_splits.py")


if __name__ == "__main__":
    main()
