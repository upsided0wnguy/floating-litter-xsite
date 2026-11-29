"""Step 8: SwAV self-supervised pretraining of a ResNet50, ONE RUN PER FOLD, using only the
training sites of that fold (never the held-out city) - this removes the pretraining leak.
Like the base paper: start from ImageNet (SwAV-FTAL), litter-free tiles, multi-crop 2x224 + 6x96.

Stability (v3): the memory queue is OFF by default (it triggered collapse at batch 64), prototype
scores are computed in float32, the epoch with the lowest loss is kept as the final backbone, and
training stops early if the loss collapses to ln(n_prototypes) (8.006 for 3000).

Usage: python 06_swav_pretrain.py --fold delft
Settings in swav_settings.json override the command line. Resumes from runs/swav_<fold>/last.pth."""
import argparse, math, random, time
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights
from config import FOLDS, TILES, RUNS, ROOT
from utils import select_tiles, save_json, load_json

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def crop_tf(size, scale, blur_kernel):
    return T.Compose([
        T.RandomResizedCrop(size, scale=scale),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.RandomApply([T.GaussianBlur(blur_kernel, sigma=(0.1, 2.0))], p=0.5),
        T.PILToTensor()])   # uint8 (4x less RAM than float32); normalised on the GPU


class MultiCropTiles(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files
        self.g = crop_tf(224, (0.14, 1.0), 23)
        self.l = crop_tf(96, (0.05, 0.14), 9)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(TILES / self.files[i]).convert("RGB")
        return [self.g(img) for _ in range(2)] + [self.l(img) for _ in range(6)]


class SwAV(nn.Module):
    def __init__(self, n_prototypes=3000, dim=128):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)  # FTAL: start from ImageNet
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(nn.Linear(2048, 2048), nn.BatchNorm1d(2048), nn.ReLU(inplace=True), nn.Linear(2048, dim))
        self.prototypes = nn.Linear(dim, n_prototypes, bias=False)

    def forward(self, crops):
        """Projection-head output for all crops (normalisation + prototypes are done in float32 outside)."""
        f = torch.cat([self.backbone(torch.cat(crops[:2])), self.backbone(torch.cat(crops[2:]))])
        return self.head(f)


@torch.no_grad()
def sinkhorn(scores, eps=0.05, iters=3):
    Q = torch.exp((scores - scores.max()) / eps).t()  # K x B (max-shift for stability)
    Q /= Q.sum()
    K, B = Q.shape
    for _ in range(iters):
        Q /= Q.sum(dim=1, keepdim=True); Q /= K
        Q /= Q.sum(dim=0, keepdim=True); Q /= B
    return (Q * B).t()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=list(FOLDS))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.075)
    ap.add_argument("--final-lr", type=float, default=7.5e-5)
    ap.add_argument("--wd", type=float, default=1e-6)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--n-prototypes", type=int, default=3000)
    ap.add_argument("--queue-length", type=int, default=3840)
    ap.add_argument("--epoch-queue-starts", type=int, default=10**6, help="queue OFF by default (caused collapse)")
    ap.add_argument("--max-tiles", type=int, default=0, help="subsample tiles to save time (0 = all)")
    ap.add_argument("--include-litter", action="store_true", help="also use tiles with litter (paper did not)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-sec-per-it", type=float, default=3.0,
                    help="stop if slower than this (sign that GPU memory spills into system RAM)")
    args = ap.parse_args()
    # Settings in swav_settings.json override the command line. Edit THAT file (never run_mvp.bat)
    # while run_mvp.bat is running: Windows reads a running .bat file line by line.
    sf = ROOT / "swav_settings.json"
    if sf.exists():
        over = load_json(sf).get(args.fold, {})
        for k, v in over.items():
            setattr(args, k.replace("-", "_"), v)
        if over:
            print(f"settings from swav_settings.json for fold '{args.fold}': {over}")

    out = RUNS / f"swav_{args.fold}"
    out.mkdir(parents=True, exist_ok=True)
    sites = FOLDS[args.fold]["train"]
    tiles = select_tiles(sites, {"train", "val"}, None if args.include_litter else False)
    files = [t["file"] for t in tiles]
    random.Random(0).shuffle(files)
    if args.max_tiles:
        files = files[:args.max_tiles]
    print(f"SwAV fold={args.fold} sites={sites} tiles={len(files)} (test-split images and held-out sites excluded)")
    save_json({"kind": "swav", **vars(args), "sites": sites, "n_tiles": len(files)}, out / "config.json")

    dev = torch.device("cuda")
    model = SwAV(args.n_prototypes).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    extra = {"persistent_workers": True, "prefetch_factor": 2} if args.workers > 0 else {}
    dl = torch.utils.data.DataLoader(MultiCropTiles(files), batch_size=args.batch_size, shuffle=True, drop_last=True,
                                     num_workers=args.workers, pin_memory=False, **extra)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    torch.backends.cudnn.benchmark = True   # crop sizes are fixed (224 and 96) -> faster convolutions
    bs, n_iter = args.batch_size, len(dl)
    qlen = math.ceil(args.queue_length / bs) * bs
    log_k = math.log(args.n_prototypes)
    start, queue, best_loss, best_epoch = 0, None, float("inf"), -1
    if (out / "last.pth").exists():
        ck = torch.load(out / "last.pth", map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, queue = ck["epoch"] + 1, ck.get("queue")
        best_loss, best_epoch = ck.get("best_loss", float("inf")), ck.get("best_epoch", -1)
        print(f"resumed from epoch {start} (best epoch so far {best_epoch + 1}, loss {best_loss:.3f})")

    total, t0, collapsed = args.epochs * n_iter, time.time(), False
    for ep in range(start, args.epochs):
        if ep >= args.epoch_queue_starts and queue is None:
            queue = torch.zeros(2, qlen, 128, device=dev)
        use_queue = False
        model.train()
        te = time.time()
        t_mark = None
        loss_sum = torch.zeros((), device=dev)
        for it, crops in enumerate(dl):
            step = ep * n_iter + it
            lr = args.lr * (step + 1) / n_iter if ep == 0 else \
                args.final_lr + 0.5 * (args.lr - args.final_lr) * (1 + math.cos(math.pi * step / total))
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.no_grad():
                model.prototypes.weight.copy_(F.normalize(model.prototypes.weight, dim=1))
            crops = [(c.to(dev).float().div_(255.0) - mean) / std for c in crops]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not args.no_amp):
                h = model(crops)
            z = F.normalize(h.float(), dim=1)          # float32 from here on
            scores = model.prototypes(z)
            loss = 0
            for i in range(2):
                with torch.no_grad():
                    out_i = scores[bs * i: bs * (i + 1)].detach()
                    if queue is not None:
                        if use_queue or not torch.all(queue[i, -1] == 0):
                            use_queue = True
                            out_i = torch.cat((queue[i] @ model.prototypes.weight.t(), out_i))
                        queue[i, bs:] = queue[i, :-bs].clone()
                        queue[i, :bs] = z[bs * i: bs * (i + 1)].detach()
                    q = sinkhorn(out_i, eps=args.epsilon)[-bs:]
                sub = 0
                for v in range(8):
                    if v != i:
                        sub -= torch.mean(torch.sum(q * F.log_softmax(scores[bs * v: bs * (v + 1)] / args.temperature, dim=1), dim=1))
                loss += sub / 7
            loss /= 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if ep == 0:   # freeze prototypes during the first epoch (SwAV recipe)
                model.prototypes.weight.grad = None
            opt.step()
            loss_sum += loss.detach()
            if ep == start and it in (5, 25) and n_iter > 25:   # speed check, skips start-up time
                torch.cuda.synchronize()
                if it == 5:
                    t_mark = time.time()
                else:
                    sec = (time.time() - t_mark) / 20
                    print(f"speed: {sec:.2f} s/iteration = {bs / sec:.0f} tiles/s | GPU memory peak "
                          f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                    if sec > args.max_sec_per_it:
                        raise SystemExit(f"Too slow ({sec:.1f} s/iteration). GPU memory is probably spilling into "
                                         f"system RAM: lower batch_size in swav_settings.json (e.g. 48 or 32).")
            if it % 50 == 0:
                done = step + 1 - start * n_iter
                eta = (time.time() - t0) / max(done, 1) * (total - step - 1) / 3600
                print(f"ep {ep+1}/{args.epochs} it {it}/{n_iter} loss {loss.item():.3f} lr {lr:.4f} ETA {eta:.1f} h", flush=True)

        ep_loss = (loss_sum / n_iter).item()
        if ep_loss < best_loss:   # keep the epoch with the lowest loss as the final backbone
            best_loss, best_epoch = ep_loss, ep
            torch.save(model.backbone.state_dict(), out / "backbone_best.pth")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "queue": queue,
                    "best_loss": best_loss, "best_epoch": best_epoch}, out / "last.pth")
        print(f"epoch {ep+1} done in {(time.time()-te)/60:.1f} min | mean loss {ep_loss:.3f} "
              f"(best {best_loss:.3f} at epoch {best_epoch + 1}; collapse level {log_k:.3f})", flush=True)
        if ep >= 2 and ep_loss > 0.97 * log_k:
            if best_loss < 0.95 * log_k:
                print(f"WARNING: SwAV collapsed (loss {ep_loss:.3f} ~ ln({args.n_prototypes})). "
                      f"Stopping and keeping epoch {best_epoch + 1}.", flush=True)
                collapsed = True
                break
            raise SystemExit("SwAV did not learn (loss stuck at ln(n_prototypes)). Tell Claude.")

    best = torch.load(out / "backbone_best.pth", map_location="cpu")
    torch.save(best, out / "backbone_final.pth")
    save_json({"best_epoch": best_epoch + 1, "best_loss": best_loss, "epochs_planned": args.epochs,
               "collapsed_and_stopped": collapsed, "n_tiles": len(files)}, out / "swav_summary.json")
    print(f"saved {out / 'backbone_final.pth'} (epoch {best_epoch + 1}, loss {best_loss:.3f})")


if __name__ == "__main__":
    main()
