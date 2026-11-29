"""Step 5: split training-site images into train/val/test BY RECORDING GROUP (no frame leaks).
External sites (Groningen, Amsterdam, HCMC) are test-only."""
import random, collections
from config import MANIFESTS, SPLITS_FILE, SITES, TRAIN_SITES, SPLIT_FRACTIONS, SPLIT_SEED, EXTERNAL_MAX_IMAGES
from utils import load_json, save_json


def split_groups(images, rng):
    by_g = collections.defaultdict(list)
    for r in images:
        by_g[r["group"]].append(r)
    groups = list(by_g)
    rng.shuffle(groups)
    total = len(images)
    have = {s: 0 for s in SPLIT_FRACTIONS}
    out = {}
    # make sure val and test get at least one group each, then fill by largest deficit
    order = ["test", "val"] + ["train"] * len(groups)
    for i, g in enumerate(groups):
        if i < 2 and len(groups) >= 3:
            s = order[i]                      # >=3 groups: one each for test and val first
        elif i == 0 and len(groups) == 2:
            s = "test"                        # 2 groups: train + test, no val
        else:
            s = max(SPLIT_FRACTIONS, key=lambda k: SPLIT_FRACTIONS[k] * total - have[k])
        have[s] += len(by_g[g])
        for r in by_g[g]:
            out[r["idx"]] = s
    return out, len(groups)


def main():
    rng = random.Random(SPLIT_SEED)
    splits = {}
    print(f"{'site':10s} {'groups':>6s} {'train':>12s} {'val':>12s} {'test':>12s}   (images / boxes)")
    for site in SITES:
        f = MANIFESTS / f"{site}.json"
        if not f.exists():
            continue
        imgs = load_json(f)["images"]
        if site in TRAIN_SITES:
            assign, ng = split_groups(imgs, rng)
            if ng < 5:
                print(f"  WARNING {site}: only {ng} groups - splits will be coarse")
        else:
            cap = EXTERNAL_MAX_IMAGES.get(site, 0)
            chosen = {r["idx"] for r in imgs}
            if cap and cap < len(imgs):   # stratified by subsite (e.g. HCMC drone vs bridge)
                by_sub = collections.defaultdict(list)
                for r in imgs:
                    by_sub[r["subsite"]].append(r["idx"])
                chosen = set()
                for sub, ids in by_sub.items():
                    chosen |= set(random.Random(SPLIT_SEED).sample(ids, max(1, round(cap * len(ids) / len(imgs)))))
            assign = {r["idx"]: ("test" if r["idx"] in chosen else "unused") for r in imgs}
            ng = len({r["group"] for r in imgs})
        splits[site] = {str(k): v for k, v in assign.items()}
        cnt = collections.Counter(assign.values())
        box = collections.Counter()
        for r in imgs:
            box[assign[r["idx"]]] += len(r["boxes"])
        print(f"{site:10s} {ng:6d} " + " ".join(f"{cnt[s]:5d} / {box[s]:5d}" for s in ("train", "val", "test")))
    save_json(splits, SPLITS_FILE)
    print(f"\nSaved {SPLITS_FILE}. Next: python 05_tile.py")


if __name__ == "__main__":
    main()
