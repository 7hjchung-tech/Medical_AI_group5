"""B-0 common evaluation tools: FP_BC decomposition, per-organ and CA-boundary-distance diagnostics.

Everything here is *additive*: the official-equivalent numbers still come from `metrics/cell_f1.py`.
`CellDiagnostics` reproduces the same class-aware matching (and is tested to give identical TP/FP/FN),
then splits the errors further.

What it reports (for overall, per organ, and per CA-boundary distance bin):
  * official class-aware TP / FP / FN, precision / recall / F1 for TC and BC, mF1
  * FP breakdown per class
        wrong_class : a GT cell of the OTHER class lies within the cutoff (classification error)
        dup         : a GT cell of the SAME class lies within the cutoff but was already matched
        spurious    : no GT cell of any class within the cutoff (localization / hallucination)
    FN breakdown per class
        wrong_class : a prediction of the other class lies within the cutoff
        missed      : no prediction of the other class nearby
  * class-agnostic detection P / R / F1 (a prediction matches the nearest unmatched GT of ANY class)
    and the classification accuracy / confusion of the matched pairs
    -> tells whether FP_BC comes from "where" (detection) or "what" (classification).

Distance to the CA boundary (GT tissue mask, signed, micrometres):
    positive = inside CA (distance to the nearest BG pixel), negative = outside CA (distance to the nearest CA pixel).
    Tissue pixels are ~0.778 um (actual resized MPP; nominal 0.8). A cell-FoV pixel (x, y) maps to tissue pixel
    (cx * H + (x - 512) / 4, cy * H + (y - 512) / 4) where (cx, cy) = metadata patch_{x,y}_offset (relative
    center of the cell FoV). Accuracy of the mapping is about one tissue pixel (0.8 um).
    Points on UNK tissue go to the "unk" bin; a tissue patch without any CA puts all points in "out>100"
    and one that is all CA in "in>100" (the cell FoV is >= 307 um away from the tissue-patch border).
Bins (um): out>100, out50-100, out20-50, out0-20, in0-20, in20-50, in50-100, in>100, unk.
TP and FN of a bin are assigned by the GT cell position, FP by the prediction position.
F1 of a class that has no GT and no prediction in a group is NaN (reported as None in JSON).

Usage:
    diag = CellDiagnostics()
    diag.update(pred, gt, organ="kidney", context=make_context(tissue_mask, offset))
    result = diag.to_dict();  print(diagnostics_to_markdown(result))
`pred` is (P, 4) [x, y, internal_cls, conf] and `gt` is (G, 3) [x, y, internal_cls], same as `CellF1`.
"""
import collections
import math
import warnings

import numpy as np
from scipy import ndimage

from ocelot.data.labels import CELL_BC, CELL_TC, TISSUE_BG, TISSUE_CA
from ocelot.metrics.cell_f1 import DISTANCE_CUTOFF

CLASSES = {CELL_TC: "tc", CELL_BC: "bc"}
CELL_IMG_PX = 1024          # cell FoV image size (0.2 MPP)
CELL_PX_PER_TISSUE_PX = 4   # tissue image is the 4x downsampled FoV
TISSUE_UM_PER_PX = 0.778  # actual resized tissue MPP (reports/data_report.md); nominal 0.8

BIN_EDGES_UM = (-100, -50, -20, 0, 20, 50, 100)
BIN_NAMES = ("out>100", "out50-100", "out20-50", "out0-20", "in0-20", "in20-50", "in50-100", "in>100", "unk")
UNK_BIN = len(BIN_NAMES) - 1


# ---------------------------------------------------------------- distance to the CA boundary
def signed_ca_distance_um(tissue_mask):
    """tissue_mask: (H, W) internal ids (0 BG, 1 CA, 255 UNK). Returns float32 (H, W) in um, NaN on UNK."""
    m = np.asarray(tissue_mask)
    ca, bg = m == TISSUE_CA, m == TISSUE_BG
    inf = np.full(m.shape, np.inf, dtype=np.float64)
    d_in = ndimage.distance_transform_edt(~bg) if bg.any() else inf   # CA pixel -> nearest BG pixel
    d_out = ndimage.distance_transform_edt(~ca) if ca.any() else inf  # BG pixel -> nearest CA pixel
    d = np.full(m.shape, np.nan, dtype=np.float64)
    d[ca] = d_in[ca]
    d[bg] = -d_out[bg]
    return (d * TISSUE_UM_PER_PX).astype(np.float32)


class TissueContext:
    """Signed CA-boundary distance map of one tissue patch + the offset of the cell FoV inside it."""

    def __init__(self, dist_um, offset):
        self.dist_um = np.asarray(dist_um)
        self.offset = (float(offset[0]), float(offset[1]))

    def bins(self, xy):
        """xy: (N, 2) cell-FoV pixel coordinates -> (N,) bin index into BIN_NAMES."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if len(xy) == 0:
            return np.zeros(0, dtype=np.int64)
        h, w = self.dist_um.shape
        tx = self.offset[0] * w + (xy[:, 0] - CELL_IMG_PX / 2) / CELL_PX_PER_TISSUE_PX
        ty = self.offset[1] * h + (xy[:, 1] - CELL_IMG_PX / 2) / CELL_PX_PER_TISSUE_PX
        ix = np.clip(np.rint(tx).astype(np.int64), 0, w - 1)
        iy = np.clip(np.rint(ty).astype(np.int64), 0, h - 1)
        d = self.dist_um[iy, ix].astype(np.float64)
        out = np.digitize(d, BIN_EDGES_UM, right=True)  # edges[i-1] < d <= edges[i]
        out[np.isnan(d)] = UNK_BIN
        return out


def make_context(tissue_mask, offset):
    return TissueContext(signed_ca_distance_um(tissue_mask), offset)


def load_contexts(root, split, ids):
    """Read GT tissue masks + FoV offsets from the OCELOT folder -> {id: TissueContext}. GT only (val/train)."""
    import json
    from pathlib import Path

    from PIL import Image

    from ocelot.data.labels import tissue_raw_to_internal

    root = Path(root)
    meta = json.loads((root / "metadata.json").read_text())["sample_pairs"]
    ctx = {}
    for i in ids:
        mask = tissue_raw_to_internal(np.array(Image.open(root / f"annotations/{split}/tissue/{i}.png")))
        ctx[i] = make_context(mask, (meta[i]["patch_x_offset"], meta[i]["patch_y_offset"]))
    return ctx


# ---------------------------------------------------------------- matching
def match_detailed(pred, gt, cutoff=DISTANCE_CUTOFF):
    """Same greedy rule as the official evaluation (`cell_f1.match_one_class`) but returns the pairing.

    pred: (P, 3) [x, y, conf]; gt: (G, 2). Returns (P,) int array: index of the matched GT, -1 for FP.
    """
    pred = np.asarray(pred, np.float32).reshape(-1, 3)
    gt = np.asarray(gt, np.float32).reshape(-1, 2)
    out = np.full(len(pred), -1, dtype=np.int64)
    if len(pred) == 0 or len(gt) == 0:
        return out
    distance = np.linalg.norm(pred[:, None, :2] - gt[None, :, :2], axis=2)
    ok = distance <= cutoff
    for p in np.argsort(-pred[:, 2]):
        nb = ok[p].nonzero()[0]
        if len(nb):
            g = nb[np.argmin(distance[p, nb])]
            out[p] = g
            ok[:, g] = False
    return out


# ---------------------------------------------------------------- accumulation
class CellDiagnostics:
    def __init__(self, cutoff=DISTANCE_CUTOFF):
        self.cutoff = cutoff
        self.overall = collections.Counter()
        self.by_organ = collections.defaultdict(collections.Counter)
        self.by_bin = collections.defaultdict(collections.Counter)

    def _bump(self, key, organ, b, n=1):
        self.overall[key] += n
        if organ is not None:
            self.by_organ[organ][key] += n
        if b is not None:
            self.by_bin[int(b)][key] += n

    def update(self, pred, gt, organ=None, context=None):
        pred = np.asarray(pred, np.float64).reshape(-1, 4)
        gt = np.asarray(gt, np.float64).reshape(-1, 3)
        pbin = context.bins(pred[:, :2]) if context is not None else np.full(len(pred), None)
        gbin = context.bins(gt[:, :2]) if context is not None else np.full(len(gt), None)
        dist = (np.linalg.norm(pred[:, None, :2] - gt[None, :, :2], axis=2) if len(pred) and len(gt)
                else np.zeros((len(pred), len(gt))))
        near = dist <= self.cutoff
        pcls, gcls = pred[:, 2], gt[:, 2]

        # ---- class-aware (official) matching + error decomposition
        for c, name in CLASSES.items():
            pi, gi = np.nonzero(pcls == c)[0], np.nonzero(gcls == c)[0]
            p2g = match_detailed(pred[pi][:, [0, 1, 3]], gt[gi][:, :2], self.cutoff)
            hit = np.zeros(len(gi), dtype=bool)
            hit[p2g[p2g >= 0]] = True
            for j in gi:
                self._bump(f"n_gt_{name}", organ, gbin[j])
            for i in pi:
                self._bump(f"n_pred_{name}", organ, pbin[i])
            for k, i in enumerate(pi):
                if p2g[k] >= 0:
                    self._bump(f"tp_{name}", organ, gbin[gi[p2g[k]]])
                    continue
                self._bump(f"fp_{name}", organ, pbin[i])
                if near[i, gcls == c].any():
                    kind = "dup"
                elif near[i, gcls != c].any():
                    kind = "wrong_class"
                else:
                    kind = "spurious"
                self._bump(f"fp_{name}_{kind}", organ, pbin[i])
            for k, j in enumerate(gi):
                if hit[k]:
                    continue
                self._bump(f"fn_{name}", organ, gbin[j])
                kind = "wrong_class" if near[pcls != c, j].any() else "missed"
                self._bump(f"fn_{name}_{kind}", organ, gbin[j])

        # ---- class-agnostic detection + classification of the matched pairs
        p2g = match_detailed(pred[:, [0, 1, 3]], gt[:, :2], self.cutoff)
        hit = np.zeros(len(gt), dtype=bool)
        hit[p2g[p2g >= 0]] = True
        for i in range(len(pred)):
            if p2g[i] < 0:
                self._bump("ag_fp", organ, pbin[i])
                continue
            j = p2g[i]
            self._bump("ag_tp", organ, gbin[j])
            self._bump(f"conf_{CLASSES[int(gcls[j])]}_{CLASSES[int(pcls[i])]}", organ, gbin[j])
        for j in np.nonzero(~hit)[0]:
            self._bump("ag_fn", organ, gbin[j])

    # ------------------------------------------------------------ results
    def to_dict(self):
        out = {"overall": summarize(self.overall)}
        out["by_organ"] = {o: summarize(c) for o, c in sorted(self.by_organ.items())}
        if self.by_bin:
            out["by_distance_bin"] = {BIN_NAMES[b]: summarize(self.by_bin[b]) for b in sorted(self.by_bin)}
        return out


def _prf(tp, fp, fn):
    p = tp / (tp + fp + 1e-7)
    r = tp / (tp + fn + 1e-7)
    f1 = 2 * p * r / (p + r + 1e-7) if (tp + fp + fn) > 0 else math.nan
    return p, r, f1


def summarize(c):
    """Counter -> metrics dict. Same formulas as the official evaluation (eps 1e-7)."""
    r = {}
    f1s = []
    for name in CLASSES.values():
        tp, fp, fn = c[f"tp_{name}"], c[f"fp_{name}"], c[f"fn_{name}"]
        p, rc, f1 = _prf(tp, fp, fn)
        f1s.append(f1)
        r.update({f"n_gt_{name}": c[f"n_gt_{name}"], f"n_pred_{name}": c[f"n_pred_{name}"],
                  f"tp_{name}": tp, f"fp_{name}": fp, f"fn_{name}": fn,
                  f"precision_{name}": p, f"recall_{name}": rc, f"f1_{name}": f1})
        for kind in ("dup", "wrong_class", "spurious"):
            r[f"fp_{name}_{kind}"] = c[f"fp_{name}_{kind}"]
            r[f"fp_{name}_{kind}_frac"] = c[f"fp_{name}_{kind}"] / fp if fp else math.nan
        for kind in ("wrong_class", "missed"):
            r[f"fn_{name}_{kind}"] = c[f"fn_{name}_{kind}"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r["mf1"] = float(np.nanmean(f1s)) if not all(math.isnan(v) for v in f1s) else math.nan
    ag_p, ag_r, ag_f1 = _prf(c["ag_tp"], c["ag_fp"], c["ag_fn"])
    r.update({"ag_tp": c["ag_tp"], "ag_fp": c["ag_fp"], "ag_fn": c["ag_fn"],
              "ag_precision": ag_p, "ag_recall": ag_r, "ag_f1": ag_f1})
    conf = {f"{g}_{p}": c[f"conf_{g}_{p}"] for g in CLASSES.values() for p in CLASSES.values()}
    r.update({f"conf_{k}": v for k, v in conf.items()})
    n_pair = sum(conf.values())
    r["cls_acc"] = (conf["tc_tc"] + conf["bc_bc"]) / n_pair if n_pair else math.nan
    n_tc, n_bc = conf["tc_tc"] + conf["tc_bc"], conf["bc_tc"] + conf["bc_bc"]
    r["tc_as_bc_rate"] = conf["tc_bc"] / n_tc if n_tc else math.nan
    r["bc_as_tc_rate"] = conf["bc_tc"] / n_bc if n_bc else math.nan
    return r


# ---------------------------------------------------------------- reporting
def jsonable(x):
    """NaN -> None, numpy scalars -> python (for json.dump)."""
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def _f(v, d=1, pct=True):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v * 100:.{d}f}" if pct else f"{v:.{d}f}"


def diagnostics_to_markdown(res, title=""):
    """res = CellDiagnostics.to_dict(). Markdown tables in the team's common report format (values in %)."""
    o = res["overall"]
    L = [f"## {title}" if title else "## Cell diagnostics (B-0)", ""]
    L += ["| mF1 | F1_TC | F1_BC | P_BC | R_BC | P_TC | R_TC | det F1 (class-agnostic) | cls acc | TC→BC | BC→TC |",
          "|---|---|---|---|---|---|---|---|---|---|---|",
          f"| {_f(o['mf1'])} | {_f(o['f1_tc'])} | {_f(o['f1_bc'])} | {_f(o['precision_bc'])} | {_f(o['recall_bc'])} "
          f"| {_f(o['precision_tc'])} | {_f(o['recall_tc'])} | {_f(o['ag_f1'])} | {_f(o['cls_acc'])} "
          f"| {_f(o['tc_as_bc_rate'])} | {_f(o['bc_as_tc_rate'])} |", ""]
    L += ["### FP / FN breakdown (counts)", "",
          "| class | TP | FP | FP wrong-class | FP dup | FP spurious | FN | FN wrong-class | FN missed |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name in ("tc", "bc"):
        L.append(f"| {name.upper()} | {o[f'tp_{name}']} | {o[f'fp_{name}']} | {o[f'fp_{name}_wrong_class']} "
                 f"| {o[f'fp_{name}_dup']} | {o[f'fp_{name}_spurious']} | {o[f'fn_{name}']} "
                 f"| {o[f'fn_{name}_wrong_class']} | {o[f'fn_{name}_missed']} |")
    L.append("")

    def table(head, groups):
        t = [f"### {head}", "",
             "| group | #GT TC | #GT BC | mF1 | F1_TC | F1_BC | P_BC | FP_BC (wrong-class / dup / spurious) | det F1 |",
             "|---|---|---|---|---|---|---|---|---|"]
        for k, g in groups.items():
            t.append(f"| {k} | {g['n_gt_tc']} | {g['n_gt_bc']} | {_f(g['mf1'])} | {_f(g['f1_tc'])} | {_f(g['f1_bc'])} "
                     f"| {_f(g['precision_bc'])} | {g['fp_bc']} ({g['fp_bc_wrong_class']} / {g['fp_bc_dup']} / "
                     f"{g['fp_bc_spurious']}) | {_f(g['ag_f1'])} |")
        return t + [""]

    if res.get("by_organ"):
        L += table("Per organ", res["by_organ"])
    if res.get("by_distance_bin"):
        L += table("Per distance to CA boundary (um; in = inside CA)", res["by_distance_bin"])
    return "\n".join(L)
