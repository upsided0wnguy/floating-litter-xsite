"""Detection + counting metrics (NumPy only). Matching: greedy by score, IoU >= 0.5, per tile.
Because matching is done in descending score order, thresholding = taking a prefix, and
bootstrapping over source images = re-weighting predictions by their image's weight."""
import math
import numpy as np
from utils import iou_matrix


class MatchedSet:
    def __init__(self, gt_tiles, preds, iou_thr=0.5):
        img_ids = sorted({t["image"] for t in gt_tiles})
        self.images = img_ids
        pos = {k: i for i, k in enumerate(img_ids)}
        self.n_img = len(img_ids)
        self.n_gt_img = np.zeros(self.n_img)
        sc, tp, im, emp = [], [], [], []
        for t in gt_tiles:
            gi = pos[t["image"]]
            gt = t["boxes"]
            self.n_gt_img[gi] += len(gt)
            P = sorted(preds.get(t["file"], []), key=lambda p: -p[4])
            if not P:
                continue
            iou = iou_matrix([p[:4] for p in P], gt) if gt else np.zeros((len(P), 0))
            used = np.zeros(len(gt), bool)
            for k, p in enumerate(P):
                hit = False
                if len(gt):
                    cand = np.where(~used & (iou[k] >= iou_thr))[0]
                    if len(cand):
                        used[cand[np.argmax(iou[k, cand])]] = True
                        hit = True
                sc.append(p[4]); tp.append(hit); im.append(gi); emp.append(len(gt) == 0)
        o = np.argsort(-np.asarray(sc, float), kind="stable")
        self.scores = np.asarray(sc, float)[o]
        self.tp = np.asarray(tp, bool)[o]
        self.img = np.asarray(im, int)[o]
        self.on_empty = np.asarray(emp, bool)[o]

    # ---- weights: one weight per source image (1 = normal, bootstrap = resample counts)
    def _w(self, w):
        return np.ones(self.n_img) if w is None else np.asarray(w, float)

    def ap50(self, w=None):
        w = self._w(w)
        total = float((w * self.n_gt_img).sum())
        if total == 0:
            return float("nan")
        wp = w[self.img]
        ctp = np.cumsum(wp * self.tp)
        cfp = np.cumsum(wp * ~self.tp)
        rec = ctp / total
        prec = ctp / np.maximum(ctp + cfp, 1e-12)
        mrec = np.concatenate([[0.0], rec, [1.0]])
        mpre = np.concatenate([[0.0], prec, [0.0]])
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        i = np.where(mrec[1:] != mrec[:-1])[0]
        return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))

    def at_threshold(self, t, w=None):
        w = self._w(w)
        keep = self.scores >= t
        wp = w[self.img][keep]
        TP = float((wp * self.tp[keep]).sum())
        FP = float((wp * ~self.tp[keep]).sum())
        FPe = float((wp * self.on_empty[keep]).sum())
        G = float((w * self.n_gt_img).sum())
        FN = G - TP
        P = TP / (TP + FP) if TP + FP else 0.0
        R = TP / G if G else float("nan")
        F1 = 2 * P * R / (P + R) if (P + R) else 0.0
        return {"TP": TP, "FP": FP, "FN": FN, "FP_empty_tiles": FPe, "precision": P, "recall": R, "F1": F1}

    def best_f1_threshold(self):
        if len(self.scores) == 0:
            return 0.5
        G = self.n_gt_img.sum()
        ctp = np.cumsum(self.tp)
        cfp = np.cumsum(~self.tp)
        f1 = 2 * ctp / np.maximum(ctp + cfp + G, 1e-12)
        # only cut between different scores
        last_of_score = np.r_[self.scores[1:] != self.scores[:-1], True]
        f1 = np.where(last_of_score, f1, -1)
        return float(self.scores[int(np.argmax(f1))])

    def counts(self, t, w=None):
        """Per source image: predicted boxes (score>=t) vs annotated boxes, both at tile level."""
        w = self._w(w)
        pred = np.bincount(self.img[self.scores >= t], minlength=self.n_img).astype(float)
        gt = self.n_gt_img
        err = pred - gt
        sw = w.sum()
        mae = float((w * np.abs(err)).sum() / sw)
        bias = float((w * err).sum() / sw)
        mp, mg = (w * pred).sum() / sw, (w * gt).sum() / sw
        vp, vg = (w * (pred - mp) ** 2).sum() / sw, (w * (gt - mg) ** 2).sum() / sw
        cov = (w * (pred - mp) * (gt - mg)).sum() / sw
        r = float(cov / math.sqrt(vp * vg)) if vp > 0 and vg > 0 else float("nan")
        ccc = float(2 * cov / (vp + vg + (mp - mg) ** 2)) if (vp + vg + (mp - mg) ** 2) > 0 else float("nan")
        ratio = float((w * pred).sum() / (w * gt).sum()) if (w * gt).sum() else float("nan")
        return {"count_MAE": mae, "count_bias": bias, "count_r": r, "count_CCC": ccc, "count_ratio": ratio}


def boot_weights(n, B, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(B):
        yield np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
