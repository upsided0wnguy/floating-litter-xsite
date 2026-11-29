"""Step 3: look inside every downloaded dataset and write data/inspect_report.txt.
Send that report to Claude (or read it) to confirm the annotation format for each site."""
import collections, io
from pathlib import Path
from PIL import Image
from config import RAW, SITES, DATA
from utils import find_images

Image.MAX_IMAGE_PIXELS = None
out = io.StringIO()


def p(*a):
    print(*a)
    print(*a, file=out)


def tree(root, depth=3):
    for d in sorted(x for x in root.rglob("*") if x.is_dir() and "_downloads" not in x.parts):
        rel = d.relative_to(root)
        if len(rel.parts) <= depth:
            n = sum(1 for f in d.iterdir() if f.is_file())
            p(f"    {'  ' * (len(rel.parts) - 1)}{rel.name}/  ({n} files)")


for site in SITES:
    root = RAW / site
    p(f"\n================ {site} ================")
    if not root.exists():
        p("  NOT DOWNLOADED")
        continue
    files = [f for f in root.rglob("*") if f.is_file() and "_downloads" not in f.parts]
    exts = collections.Counter(f.suffix.lower() for f in files)
    p("  file types:", dict(exts.most_common(12)))
    p("  folders:")
    tree(root)
    imgs = find_images(root)
    p(f"  images found: {len(imgs)}")
    for im in imgs[:3]:
        with Image.open(im) as I:
            p(f"    {im.relative_to(root)}  size={I.size}  exif_date={I.getexif().get(306)}")
    txts = [f for f in files if f.suffix.lower() == ".txt" and f.name.lower() != "classes.txt"]
    stems_img = {i.stem for i in imgs}
    if txts:
        stems_txt = {t.stem for t in txts}
        p(f"  txt label files: {len(txts)}; images with a matching txt: {len(stems_img & stems_txt)}; empty txt files: {sum(1 for t in txts if t.stat().st_size == 0)}")
        for t in txts[:3]:
            p(f"    {t.relative_to(root)}:")
            for line in t.read_text(errors='replace').splitlines()[:3]:
                p(f"      {line}")
    for ext in (".xml", ".csv", ".json", ".xlsx"):
        fl = [f for f in files if f.suffix.lower() == ext]
        if fl:
            p(f"  {ext} files: {len(fl)}  e.g. {fl[0].relative_to(root)}")
            if ext in (".xml", ".csv"):
                for line in fl[0].read_text(errors='replace').splitlines()[:25 if ext == '.xml' else 4]:
                    p(f"      {line}")
    for c in [f for f in files if f.name.lower() == "classes.txt"][:1]:
        p(f"  classes.txt: {c.read_text().strip()!r}")

(DATA / "inspect_report.txt").write_text(out.getvalue(), encoding="utf-8")
print(f"\nReport written to {DATA / 'inspect_report.txt'}")
