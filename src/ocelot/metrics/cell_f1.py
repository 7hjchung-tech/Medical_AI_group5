"""OCELOT 2023 cell detection F1 — same logic as the official evaluation.

Source: lunit-io/ocelot23algo, evaluation/eval.py @ fb1f722fe9f1504949a2991e88dd5972aafd9bc3
(`_preprocess_distance_and_confidence` + `_calc_scores`). Rules reproduced exactly:
  * per class (class must match), distance cutoff 15 px inclusive (`distance <= 15`);
  * predictions processed in order np.argsort(-confidence) with float32 confidence;
  * each prediction takes the NEAREST still-unmatched GT within the cutoff (TP) else FP;
  * TP/FP/#GT accumulated over the whole dataset; P = TP/(TP+FP+1e-7), R = TP/(GT+1e-7),
    F1 = 2PR/(P+R+1e-7); official rounds P/R/F1 to 4 decimals and mF1 = mean of rounded F1s.
Classes here use INTERNAL ids (1 = TC, 2 = BC, see data/labels.py); the official file uses 1 = BC, 2 = TC.
"""
import numpy as np

from ocelot.data.labels import CELL_BC, CELL_TC

DISTANCE_CUTOFF = 15
CLASSES = {CELL_TC: "tc", CELL_BC: "bc"}


def match_one_class(pred, gt, cutoff=DISTANCE_CUTOFF):
    """pred: (P, 3) [x, y, conf]; gt: (G, 2) [x, y] of ONE class in ONE image. Returns (tp, fp, n_gt)."""
    pred = np.asarray(pred, np.float32).reshape(-1, 3)
    gt = np.asarray(gt, np.float32).reshape(-1, 2)
    if len(pred) == 0:
        return 0, 0, len(gt)
    distance = np.linalg.norm(pred[:, None, :2] - gt[None, :, :2], axis=2)
    bool_mask = distance <= cutoff
    tp = fp = 0
    for p in np.argsort(-pred[:, 2]):
        nb = bool_mask[p].nonzero()[0]
        if len(nb) == 0:
            fp += 1
        else:
            g = nb[np.argmin(distance[p, nb])]  # first minimum, same as official `min(..., key=...)`
            tp += 1
            bool_mask[:, g] = False
    return tp, fp, len(gt)


class CellF1:
    """Accumulate over images: update(pred, gt) then compute().

    pred: (P, 4) [x, y, cls, conf]; gt: (G, 3) [x, y, cls] — internal class ids.
    """

    def __init__(self, cutoff=DISTANCE_CUTOFF):
        self.cutoff = cutoff
        self.reset()

    def reset(self):
        self.counts = {c: np.zeros(3, dtype=np.int64) for c in CLASSES}  # tp, fp, n_gt

    def update(self, pred, gt):
        pred = np.asarray(pred, np.float64).reshape(-1, 4)
        gt = np.asarray(gt, np.float64).reshape(-1, 3)
        out = {}
        for c in CLASSES:
            r = match_one_class(pred[pred[:, 2] == c][:, [0, 1, 3]], gt[gt[:, 2] == c][:, :2], self.cutoff)
            self.counts[c] += r
            out[c] = r
        return out

    @staticmethod
    def scores(counts):
        res = {}
        for c, name in CLASSES.items():
            tp, fp, n_gt = (int(v) for v in counts[c])
            p = tp / (tp + fp + 1e-7)
            r = tp / (n_gt + 1e-7)
            f1 = 2 * p * r / (p + r + 1e-7)
            res.update({f"precision_{name}": p, f"recall_{name}": r, f"f1_{name}": f1,
                        f"tp_{name}": tp, f"fp_{name}": fp, f"fn_{name}": n_gt - tp})
        res["mf1"] = (res["f1_tc"] + res["f1_bc"]) / 2
        res["mf1_official_rounded"] = (round(res["f1_tc"], 4) + round(res["f1_bc"], 4)) / 2
        return res

    def compute(self):
        return self.scores(self.counts)


def cell_f1(preds, gts, cutoff=DISTANCE_CUTOFF):
    """Convenience: lists over images."""
    m = CellF1(cutoff)
    for p, g in zip(preds, gts):
        m.update(p, g)
    return m.compute()
