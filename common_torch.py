"""Models, datasets and prediction shared by 07_train_detector.py and 08_predict.py."""
import random
from collections import OrderedDict
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.ops import MultiScaleRoIAlign
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from config import TILES, FOLDS, EXTERNAL_SITES
from utils import select_tiles, save_json


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class TileDataset(torch.utils.data.Dataset):
    def __init__(self, entries, train=False):
        self.entries, self.train = entries, train

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        t = self.entries[i]
        x = TF.to_tensor(Image.open(TILES / t["file"]).convert("RGB"))
        b = torch.tensor(t["boxes"], dtype=torch.float32).reshape(-1, 4)
        if self.train and torch.rand(1).item() < 0.5:   # horizontal flip (Detectron2 default)
            W = x.shape[-1]
            x = x.flip(-1)
            if len(b):
                b = torch.stack([W - b[:, 2], b[:, 1], W - b[:, 0], b[:, 3]], 1)
        return x, {"boxes": b, "labels": torch.ones(len(b), dtype=torch.int64)}, i


def collate(batch):
    return tuple(zip(*batch))


def load_resnet50(init, ckpt=None):
    """ResNet50 with frozen BatchNorm (standard for detection) and ImageNet or SwAV weights."""
    net = resnet50(weights=None, norm_layer=FrozenBatchNorm2d)
    if init == "imagenet":
        sd = ResNet50_Weights.IMAGENET1K_V1.get_state_dict(progress=True)
    elif init == "swav":
        sd = torch.load(ckpt, map_location="cpu")
    else:
        raise ValueError(init)
    sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.startswith("fc.")]
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch. missing={missing[:5]} unexpected={unexpected[:5]}")
    return net


class C4Backbone(nn.Module):
    """conv1..conv4 of ResNet50 (stride 16, 1024 channels) - the base paper's R50-C4 layout."""
    def __init__(self, body):
        super().__init__()
        self.body = body
        self.out_channels = 1024

    def forward(self, x):
        return OrderedDict([("0", self.body(x))])


class Res5Head(nn.Module):
    """conv5 applied after RoIAlign, then global pooling (R50-C4 box head)."""
    def __init__(self, layer4):
        super().__init__()
        self.layer4 = layer4
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return torch.flatten(self.pool(self.layer4(x)), 1)


def build_detector(arch, init, freeze, ckpt=None, min_size=800, max_size=1333):
    r = load_resnet50(init, ckpt)
    common = dict(min_size=min_size, max_size=max_size, box_batch_size_per_image=128,
                  box_nms_thresh=0.5, box_score_thresh=0.05, box_detections_per_img=100)
    if arch == "c4":
        body = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        n_frozen = {"F2": 5, "F4": 7}[freeze]   # F2: conv1+conv2 frozen; F4: conv1..conv4 frozen
        for m in list(body)[:n_frozen]:
            for p in m.parameters():
                p.requires_grad_(False)
        model = FasterRCNN(
            C4Backbone(body), num_classes=None,
            rpn_anchor_generator=AnchorGenerator(sizes=((32, 64, 128, 256, 512),), aspect_ratios=((0.5, 1.0, 2.0),)),
            box_roi_pool=MultiScaleRoIAlign(["0"], output_size=14, sampling_ratio=0),
            box_head=Res5Head(r.layer4), box_predictor=FastRCNNPredictor(2048, 2), **common)
    elif arch == "fpn":   # faster alternative; not the paper's layout
        from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
        model = FasterRCNN(_resnet_fpn_extractor(r, {"F2": 3, "F4": 1}[freeze]), num_classes=2, **common)
    else:
        raise ValueError(arch)
    return model


@torch.no_grad()
def predict(model, entries, device, batch=4, workers=4, amp=True):
    model.eval()
    dl = torch.utils.data.DataLoader(TileDataset(entries), batch_size=batch, shuffle=False,
                                     num_workers=workers, collate_fn=collate, pin_memory=False)
    out = {}
    for xs, _, idx in dl:
        xs = [x.to(device, non_blocking=True) for x in xs]
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            res = model(xs)
        for r, i in zip(res, idx):
            if len(r["boxes"]):
                b = r["boxes"].float().cpu().numpy()
                s = r["scores"].float().cpu().numpy()
                out[entries[i]["file"]] = [[round(float(v), 1) for v in bb] + [round(float(ss), 4)] for bb, ss in zip(b, s)]
    return out


def eval_sets(fold):
    """(site, split) pairs every run is evaluated on."""
    f = FOLDS[fold]
    sets = [(s, "val") for s in f["train"]] + [(s, "test") for s in f["train"]]
    sets += [(s, "test") for s in f["heldout"]] + [(s, "test") for s in EXTERNAL_SITES]
    return sets


def predict_all(model, run_dir, fold, device, batch=4, workers=4, amp=True):
    for site, split in eval_sets(fold):
        target = run_dir / "preds" / f"{site}_{split}.json"
        if target.exists():
            continue
        try:
            entries = select_tiles([site], {split})
        except FileNotFoundError:
            print(f"  skip {site}: no tiles")
            continue
        print(f"  predicting {site}/{split}: {len(entries)} tiles")
        save_json(predict(model, entries, device, batch, workers, amp), target)
