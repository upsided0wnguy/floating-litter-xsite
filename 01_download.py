"""Step 2: download the Zenodo datasets and extract them to data/raw/<site>/.
Usage:  python 01_download.py            (download + extract all)
        python 01_download.py --extract-only   (only extract zips already in data/raw/<site>/_downloads)
The Ho Chi Minh City set is on 4TU: download it in the browser (README step 2) and rerun with --extract-only."""
import argparse, zipfile, shutil
from pathlib import Path
import requests
from config import RAW, ZENODO, HCMC_URL


def download(url, dest, size=None):
    if dest.exists() and (size is None or dest.stat().st_size == size):
        print(f"  already have {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or size or 0
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {dest.name}: {done/1e6:8.1f} / {total/1e6:.1f} MB", end="")
    print()
    tmp.replace(dest)


def extract_all(site_dir):
    """Extract every zip in _downloads, then any zip found inside (2 levels)."""
    dl = site_dir / "_downloads"
    zips = sorted(dl.glob("*.zip")) if dl.exists() else []
    for z in zips:
        target = site_dir / z.stem
        if target.exists():
            print(f"  {z.name} already extracted")
            continue
        print(f"  extracting {z.name}")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(target)
    for _ in range(2):  # nested archives (e.g. the Jakarta code release)
        for z in list(site_dir.rglob("*.zip")):
            if "_downloads" in z.parts:
                continue
            target = z.with_suffix("")
            if not target.exists():
                print(f"  extracting nested {z.relative_to(site_dir)}")
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(target)
    for f in dl.glob("*.txt") if dl.exists() else []:
        shutil.copy(f, site_dir / f.name)  # e.g. classes.txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--sites", nargs="*", default=list(ZENODO))
    args = ap.parse_args()

    for site in args.sites:
        site_dir = RAW / site
        (site_dir / "_downloads").mkdir(parents=True, exist_ok=True)
        print(f"\n== {site}")
        if not args.extract_only:
            rec = requests.get(f"https://zenodo.org/api/records/{ZENODO[site]}", timeout=60).json()
            print(f"  record: {rec.get('metadata', {}).get('title')}")
            print(f"  license: {rec.get('metadata', {}).get('license', {}).get('id')}")
            for f in rec["files"]:
                url = f["links"].get("content") or f["links"]["self"]
                if not url.endswith("/content") and "/api/" in url:
                    url = url + "/content"
                download(url, site_dir / "_downloads" / Path(f["key"]).name, f.get("size"))
        extract_all(site_dir)

    hcmc = RAW / "hcmc"
    (hcmc / "_downloads").mkdir(parents=True, exist_ok=True)
    if any((hcmc / "_downloads").glob("*.zip")):
        print("\n== hcmc")
        extract_all(hcmc)
    else:
        print(f"\nHo Chi Minh City: download manually from {HCMC_URL}\n"
              f"put the zip(s) in {hcmc / '_downloads'} and run: python 01_download.py --extract-only --sites")
    print("\nDone. Next: python 02_inspect.py")


if __name__ == "__main__":
    main()
