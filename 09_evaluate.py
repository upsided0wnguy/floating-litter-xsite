"""Step 10: turn saved predictions into the paper's tables (results/*.csv).
  per_run.csv     every run x test set: AP50, P/R/F1 at the val-chosen threshold, FP on empty tiles, counts
  summary.csv     mean and SD over seeds
  comparisons.csv paired differences between arms with 95% CI (bootstrap over source images, averaged over seeds)
  rq1_gap.csv     same test images: in-domain model vs model that never saw the site"""
import argparse, csv, collections, math
import numpy as np
from config import RUNS, RESULTS, FOLDS, TRAIN_SITES
from metrics import MatchedSet, boot_weights
from utils import load_json, load_tile_index

COMPARISONS = [  # (arm A, freeze A) minus (arm B, freeze B)
    (("imagenet_neg", "F2"), ("imagenet", "F2")),   # effect of adding empty tiles
    (("swav", "F4"), ("imagenet", "F2")),           # SwAV vs standard baseline
    (("swav", "F4"), ("imagenet_neg", "F2")),       # SwAV vs baseline that also saw background
    (("swav", "F4"), ("imagenet", "F4")),           # matched freezing (if you ran it)
    (("swav", "F2"), ("imagenet", "F2")),           # matched freezing (if you ran it)
]
_gt = {}


def gt_tiles(site, split):
    if (site, split) not in _gt:
        _gt[(site, split)] = [t for t in load_tile_index(site) if t["split"] == split]
    return _gt[(site, split)]


def load_runs():
    runs = []
    for cfg_f in sorted(RUNS.glob("*/config.json")):
        cfg = load_json(cfg_f)
        if cfg.get("kind") != "detector" or not (cfg_f.parent / "done.flag").exists():
            continue
        run = {"dir": cfg_f.parent, "cfg": cfg, "sets": {}}
        val = []
        for s in FOLDS[cfg["fold"]]["train"]:
            f = run["dir"] / "preds" / f"{s}_val.json"
            if f.exists():
                val.append((s, load_json(f)))
        tiles = [t for s, _ in val for t in gt_tiles(s, "val")]
        preds = {k: v for _, p in val for k, v in p.items()}
        run["threshold"] = MatchedSet(tiles, preds).best_f1_threshold() if tiles else 0.5
        for f in sorted((run["dir"] / "preds").glob("*_test.json")):
            site = f.stem.rsplit("_", 1)[0]
            run["sets"][site] = MatchedSet(gt_tiles(site, "test"), load_json(f))
        runs.append(run)
    return runs


def key(cfg):
    return (cfg["fold"], cfg["arm"], cfg["freeze"], cfg["arch"])


def role(fold, site):
    if site in FOLDS[fold]["train"]:
        return "in-domain"
    return "cross-site" if site in FOLDS[fold]["heldout"] else "external"


def metric(S, t, name, w=None):
    if name == "AP50":
        return S.ap50(w)
    if name == "F1":
        return S.at_threshold(t, w)["F1"]
    return S.counts(t, w)[name]


def paired_ci(runs_a, runs_b, site, name, B, paired=True):
    """mean over seeds of A minus mean over seeds of B, CI by resampling source images (same draw for all)."""
    n = runs_a[0]["sets"][site].n_img
    point = np.mean([metric(r["sets"][site], r["threshold"], name) for r in runs_a]) - \
        np.mean([metric(r["sets"][site], r["threshold"], name) for r in runs_b])
    diffs = []
    for w in boot_weights(n, B):
        a = np.mean([metric(r["sets"][site], r["threshold"], name, w) for r in runs_a])
        b = np.mean([metric(r["sets"][site], r["threshold"], name, w) for r in runs_b])
        diffs.append(a - b)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return point, lo, hi


def write(rows, path):
    if not rows:
        print(f"  (no rows for {path.name})")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"  wrote {path} ({len(rows)} rows)")


def r4(x):
    return round(x, 4) if isinstance(x, float) and not math.isnan(x) else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--ci-metrics", default="AP50",
                    help="comma list of metrics that get bootstrap CIs (others: point estimate only)")
    args = ap.parse_args()
    ci_metrics = set(args.ci_metrics.split(","))
    runs = load_runs()
    print(f"{len(runs)} finished runs")

    per_run = []
    for r in runs:
        c = r["cfg"]
        for site, S in r["sets"].items():
            row = {"run": r["dir"].name, "fold": c["fold"], "arm": c["arm"], "freeze": c["freeze"], "arch": c["arch"],
                   "seed": c["seed"], "test_site": site, "role": role(c["fold"], site), "n_images": S.n_img,
                   "n_boxes": int(S.n_gt_img.sum()), "threshold": r["threshold"], "AP50": S.ap50()}
            row.update(S.at_threshold(r["threshold"]))
            row.update(S.counts(r["threshold"]))
            per_run.append({k: r4(v) for k, v in row.items()})
    write(per_run, RESULTS / "per_run.csv")

    groups = collections.defaultdict(list)
    for row in per_run:
        groups[(row["fold"], row["arm"], row["freeze"], row["arch"], row["test_site"], row["role"])].append(row)
    summary = []
    for (fold, arm, fr, arch, site, rl), rows in sorted(groups.items()):
        out = {"fold": fold, "arm": arm, "freeze": fr, "arch": arch, "test_site": site, "role": rl, "seeds": len(rows)}
        for m in ("AP50", "precision", "recall", "F1", "FP_empty_tiles", "count_MAE", "count_bias", "count_CCC", "count_ratio"):
            v = [x[m] for x in rows if isinstance(x[m], (int, float))]
            out[m + "_mean"] = r4(float(np.mean(v))) if v else ""
            out[m + "_sd"] = r4(float(np.std(v, ddof=1))) if len(v) > 1 else ""
        summary.append(out)
    write(summary, RESULTS / "summary.csv")

    by_cfg = collections.defaultdict(list)
    for r in runs:
        by_cfg[key(r["cfg"])].append(r)
    comps = []
    for (fold, arm, fr, arch), ra in by_cfg.items():
        for (A, Bc) in COMPARISONS:
            if (arm, fr) != A:
                continue
            rb = by_cfg.get((fold, Bc[0], Bc[1], arch))
            if not rb:
                continue
            for site in sorted(set(ra[0]["sets"]) & set(rb[0]["sets"])):
                row = {"fold": fold, "arch": arch, "A": f"{A[0]}-{A[1]}", "B": f"{Bc[0]}-{Bc[1]}",
                       "test_site": site, "role": role(fold, site), "seeds_A": len(ra), "seeds_B": len(rb)}
                for m in ("AP50", "F1", "count_MAE"):
                    if m in ci_metrics:
                        p, lo, hi = paired_ci(ra, rb, site, m, args.boot)
                        row[f"d{m}"], row[f"d{m}_lo"], row[f"d{m}_hi"] = r4(float(p)), r4(float(lo)), r4(float(hi))
                    else:   # point estimate only (fast)
                        p = np.mean([metric(r["sets"][site], r["threshold"], m) for r in ra]) - \
                            np.mean([metric(r["sets"][site], r["threshold"], m) for r in rb])
                        row[f"d{m}"], row[f"d{m}_lo"], row[f"d{m}_hi"] = r4(float(p)), "", ""
                comps.append(row)
                print(f"  {fold:8s} {row['A']:>16s} - {row['B']:<16s} {site:10s} dAP50 {row['dAP50']:+.3f} [{row['dAP50_lo']:+.3f}, {row['dAP50_hi']:+.3f}]")
    write(comps, RESULTS / "comparisons.csv")

    gap = []
    for site in TRAIN_SITES:
        for (fold, arm, fr, arch), rs in by_cfg.items():
            if fold == "all" or site not in FOLDS[fold]["train"] or site not in rs[0]["sets"]:
                continue
            cross_f = [f for f in FOLDS if f != "all" and site in FOLDS[f]["heldout"]]
            for cf in cross_f:
                rc = by_cfg.get((cf, arm, fr, arch))
                if not rc or site not in rc[0]["sets"]:
                    continue
                row = {"site": site, "arm": arm, "freeze": fr, "arch": arch,
                       "AP50_in_domain": r4(float(np.mean([x["sets"][site].ap50() for x in rs]))),
                       "AP50_cross_site": r4(float(np.mean([x["sets"][site].ap50() for x in rc])))}
                p, lo, hi = paired_ci(rs, rc, site, "AP50", args.boot)
                row.update({"gap": r4(float(p)), "gap_lo": r4(float(lo)), "gap_hi": r4(float(hi))})
                gap.append(row)
    write(gap, RESULTS / "rq1_gap.csv")


if __name__ == "__main__":
    main()
