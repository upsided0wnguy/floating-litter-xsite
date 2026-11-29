"""Re-run predictions for a finished run (e.g. after adding a new test site).
Usage: python 08_predict.py runs/delft_swav_F4_c4_s0"""
import sys
from pathlib import Path
import torch
from utils import load_json
from common_torch import build_detector, predict_all


def main():
    run = Path(sys.argv[1])
    c = load_json(run / "config.json")
    init = "swav" if c["arm"] == "swav" else "imagenet"
    ckpt = c.get("swav_ckpt") or str(run.parent / f"swav_{c['fold']}" / "backbone_final.pth")
    dev = torch.device("cuda")
    model = build_detector(c["arch"], init, c["freeze"], ckpt if init == "swav" else None, c["min_size"]).to(dev)
    model.load_state_dict(torch.load(run / "best.pth", map_location=dev))
    predict_all(model, run, c["fold"], dev, workers=c["workers"], amp=not c["no_amp"])
    (run / "done.flag").write_text("ok")
    print("done")


if __name__ == "__main__":
    main()
