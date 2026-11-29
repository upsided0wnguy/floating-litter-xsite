"""Step 7/9: fine-tune Faster R-CNN for one fold / arm / seed, then predict all test sets.
Arms:  imagenet      ImageNet init, litter tiles only (the base paper's baseline)
       imagenet_neg  ImageNet init + litter-free tiles as negatives (controls for 'seeing background')
       swav          SwAV backbone from 06_swav_pretrain.py for this fold
Example: python 07_train_detector.py --fold delft --arm swav --freeze F4 --seed 0"""
import argparse, csv, random, time
import torch
from config import FOLDS, RUNS
from utils import select_tiles, save_json
from metrics import MatchedSet
from common_torch import seed_all, TileDataset, collate, build_detector, predict, predict_all

DEFAULT_FREEZE = {"imagenet": "F2", "imagenet_neg": "F2", "swav": "F4"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=list(FOLDS))
    ap.add_argument("--arm", required=True, choices=list(DEFAULT_FREEZE))
    ap.add_argument("--freeze", choices=["F2", "F4"])
    ap.add_argument("--arch", default="c4", choices=["c4", "fpn"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01, help="0.02 at batch 16 in Detectron2 -> 0.01 at batch 8")
    ap.add_argument("--min-size", type=int, default=800, help="tiles are upscaled to this (Detectron2 default)")
    ap.add_argument("--neg-ratio", type=float, default=1.0, help="imagenet_neg: empty tiles per litter tile")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--val-empty", type=int, default=1000, help="empty val tiles used for checkpoint selection")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--swav-ckpt", default=None)
    args = ap.parse_args()
    args.freeze = args.freeze or DEFAULT_FREEZE[args.arm]
    name = f"{args.fold}_{args.arm}_{args.freeze}_{args.arch}_s{args.seed}"
    run = RUNS / name
    if (run / "done.flag").exists():
        print(f"{name} already done - skipping")
        return
    run.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    dev = torch.device("cuda")
    amp = not args.no_amp

    sites = FOLDS[args.fold]["train"]
    train = select_tiles(sites, {"train"}, True)
    n_lit = len(train)
    if args.arm == "imagenet_neg":
        empty = select_tiles(sites, {"train"}, False)
        train += random.Random(args.seed).sample(empty, min(len(empty), int(n_lit * args.neg_ratio)))
    val = select_tiles(sites, {"val"}, True)
    val_empty = select_tiles(sites, {"val"}, False)
    val += random.Random(0).sample(val_empty, min(len(val_empty), args.val_empty))
    print(f"{name}: train tiles {len(train)} ({n_lit} with litter), val tiles {len(val)}")

    ckpt = args.swav_ckpt or str(RUNS / f"swav_{args.fold}" / "backbone_final.pth")
    init = "swav" if args.arm == "swav" else "imagenet"
    model = build_detector(args.arch, init, args.freeze, ckpt if init == "swav" else None, args.min_size).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)   # float16 mixed precision (box coords stay precise)
    save_json({"kind": "detector", **vars(args), "name": name, "train_sites": sites,
               "n_train_tiles": len(train), "n_litter_tiles": n_lit}, run / "config.json")

    # Detectron2 drops images without boxes by default; here empty tiles are used only in imagenet_neg.
    dl = torch.utils.data.DataLoader(TileDataset(train, train=True), batch_size=args.batch_size, shuffle=True,
                                     drop_last=True, num_workers=args.workers, collate_fn=collate,
                                     pin_memory=False, persistent_workers=args.workers > 0)
    log = open(run / "log.csv", "w", newline="")
    wr = csv.writer(log)
    wr.writerow(["iter", "loss", "val_AP50"])
    best, it, t0 = -1.0, 0, time.time()
    while it < args.iters:
        model.train()
        for xs, ts, _ in dl:
            lr = args.lr * min(1.0, 0.001 + it / 500) * (0.1 if it >= 0.75 * args.iters else 1.0)  # warm-up, x0.1 decay at 75%
            for g in opt.param_groups:
                g["lr"] = lr
            xs = [x.to(dev, non_blocking=True) for x in xs]
            ts = [{k: v.to(dev) for k, v in t.items()} for t in ts]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                losses = model(xs, ts)
            loss = sum(l.float() for l in losses.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            it += 1
            if it % 50 == 0:
                eta = (time.time() - t0) / it * (args.iters - it) / 60
                print(f"it {it}/{args.iters} loss {loss.item():.3f} ETA {eta:.0f} min", flush=True)
            if it % args.eval_every == 0 or it == args.iters:
                preds = predict(model, val, dev, workers=args.workers, amp=amp)
                ap50 = MatchedSet(val, preds).ap50()
                wr.writerow([it, round(loss.item(), 4), round(ap50, 4)]); log.flush()
                print(f"  val AP50 {ap50:.4f} (best {max(best, ap50):.4f})")
                if ap50 > best:
                    best = ap50
                    torch.save(model.state_dict(), run / "best.pth")
                model.train()
            if it >= args.iters:
                break
    log.close()
    print(f"training done in {(time.time()-t0)/60:.0f} min, best val AP50 {best:.4f}")
    model.load_state_dict(torch.load(run / "best.pth", map_location=dev))
    predict_all(model, run, args.fold, dev, workers=args.workers, amp=amp)
    (run / "done.flag").write_text("ok")


if __name__ == "__main__":
    main()
