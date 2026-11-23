#!/usr/bin/env python
"""A-2 evaluation-only analyses on the B0 baselines (no training):

K1  organ-wise post-processing: pick (threshold_abs, min_distance) per organ on val instead of one global pair.
    Control: the same per-group tuning with organ labels shuffled across images (same group sizes), so the
    gain that comes only from having 6x more tuned knobs is visible.
A2-0b  where B0's errors are: every GT / predicted cell gets its signed distance to the CA boundary (um, negative =
    inside CA, same bands as a2_organ_curves.py); per band: TC/BC F1 and the error mix
    (missed cell / spurious point / TC<->BC confusion).

    PYTHONPATH=src python scripts/a2_k1_errors.py [--exps cell_r50bt_s0 cell_r50bt_s1 cell_r50bt_s2] [--shuffles 20]

Runs on GPU if available, otherwise CPU (fp32). Writes reports/a2_k1.csv and reports/a2_errors_by_distance.csv.
val only; test stays locked.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2_organ_curves import EDGES_UM, LABELS, NO_BOUNDARY, signed_distance_px  # noqa: E402

from ocelot.engine.evaluate import infer, make_loader, match_labels  # noqa: E402
from ocelot.metrics.cell_f1 import DISTANCE_CUTOFF, CellF1, match_one_class  # noqa: E402
from ocelot.models.build import build_model  # noqa: E402
from ocelot.postprocess import cell_probs_to_points  # noqa: E402
from ocelot.utils import load_config, resolve  # noqa: E402

CLS = (1, 2)  # internal: 1 = TC, 2 = BC
BANDS = LABELS + [NO_BOUNDARY]


def f1(tp, fp, fn):
    p = tp / (tp + fp + 1e-7)
    r = tp / (tp + fn + 1e-7)
    return 2 * p * r / (p + r + 1e-7)


def mf1(c):
    """c: array [2 classes, 3] = tp, fp, n_gt."""
    return float(np.mean([f1(c[k, 0], c[k, 1], c[k, 2] - c[k, 0]) for k in range(2)]))


def counts(pred, gt):
    out = np.zeros((2, 3), np.int64)
    for k, c in enumerate(CLS):
        out[k] = match_one_class(pred[pred[:, 2] == c][:, [0, 1, 3]], gt[gt[:, 2] == c][:, :2], DISTANCE_CUTOFF)
    return out


def distances_um(root, sid, m, xy):
    """Signed distance (um) of cell-image points xy (N, 2) to the CA boundary; None if the patch has no boundary."""
    raw = np.array(Image.open(root / f"annotations/val/tissue/{sid}.png"))
    raw = raw[..., 0] if raw.ndim == 3 else raw
    sd = signed_distance_px(raw)
    if sd is None:
        return None
    size = raw.shape[0]
    half = size / 8
    x0 = int(round(m["patch_x_offset"] * size - half))
    y0 = int(round(m["patch_y_offset"] * size - half))
    mpp_t = float(m.get("tissue", {}).get("resized_mpp_x") or 0.778)
    if len(xy) == 0:
        return np.zeros(0, np.float32)
    tx = np.clip((x0 + xy[:, 0] / 4.0).astype(int), 0, size - 1)
    ty = np.clip((y0 + xy[:, 1] / 4.0).astype(int), 0, size - 1)
    return sd[ty, tx] * mpp_t


def band_of(d):
    """distances (N,) or None -> band labels (N,)."""
    if d is None:
        return None
    out = np.full(len(d), "", dtype=object)
    for lo, hi, lab in zip(EDGES_UM[:-1], EDGES_UM[1:], LABELS):
        out[(d >= lo) & (d < hi)] = lab
    return out  # "" = on UNK pixels (skipped)


def near_other_class(src, dst, cutoff=DISTANCE_CUTOFF):
    """For each src point, is there a dst point of the OTHER class within cutoff?"""
    if len(src) == 0 or len(dst) == 0:
        return np.zeros(len(src), bool)
    d = np.linalg.norm(src[:, None, :2].astype(np.float32) - dst[None, :, :2].astype(np.float32), axis=2)
    other = src[:, None, 2] != dst[None, :, 2]
    return ((d <= cutoff) & other).any(1)


def run_exp(exp, args, device):
    cfg = load_config(resolve(args.config), [f"exp_name={exp}"] + args.opts)
    run = resolve("runs") / exp
    model = build_model(cfg, pretrained=False).to(device)
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    pp = json.loads((run / "postprocess.json").read_text()) if (run / "postprocess.json").exists() \
        else {"threshold_abs": cfg["eval"]["threshold_abs"], "min_distance": cfg["eval"]["min_distance"]}
    combos = [(t, d) for t in cfg["eval"]["sweep_thresholds"] for d in cfg["eval"]["sweep_min_distances"]]
    best = (pp["threshold_abs"], pp["min_distance"])
    root = resolve(cfg["data"]["root"])
    pairs = json.loads((root / "metadata.json").read_text())["sample_pairs"]
    loader = make_loader(cfg, "val", batch_size=args.batch)
    amp = cfg["train"].get("amp", "fp16") if device == "cuda" else "fp32"

    per_img = []                       # (organ, counts[n_combo, 2, 3])
    err = defaultdict(lambda: np.zeros(10, np.int64))
    # err[band] = tp_tc, fp_tc, fn_tc, tp_bc, fp_bc, fn_bc, fn_missed, fn_confused, fp_spurious, fp_confused
    n = 0
    for meta, probs, gt in infer(model, loader, "cell", amp, device, cfg):
        gt = np.asarray(gt, np.float64).reshape(-1, 3)
        c = np.zeros((len(combos), 2, 3), np.int64)
        pred_best = None
        for i, (t, d) in enumerate(combos):
            p = cell_probs_to_points(probs, d, t)
            c[i] = counts(p, gt)
            if (t, d) == best:
                pred_best = p
        per_img.append((meta["organ"], c))
        if pred_best is None:
            pred_best = cell_probs_to_points(probs, best[1], best[0])

        m = pairs[meta["id"]]
        p_hit, g_hit = match_labels(pred_best, gt)
        bg = band_of(distances_um(root, meta["id"], m, gt[:, :2]))
        bp = band_of(distances_um(root, meta["id"], m, pred_best[:, :2]))
        if bg is None:
            bg = np.full(len(gt), NO_BOUNDARY, dtype=object)
            bp = np.full(len(pred_best), NO_BOUNDARY, dtype=object)
        g_conf = near_other_class(gt, pred_best)
        p_conf = near_other_class(pred_best, gt)
        for k, cl in enumerate(CLS):
            for j in np.nonzero(gt[:, 2] == cl)[0]:
                if bg[j]:
                    e = err[bg[j]]
                    if g_hit[j]:
                        e[3 * k] += 1
                    else:
                        e[3 * k + 2] += 1
                        e[7 if g_conf[j] else 6] += 1
            for j in np.nonzero(pred_best[:, 2] == cl)[0]:
                if bp[j] and not p_hit[j]:
                    e = err[bp[j]]
                    e[3 * k + 1] += 1
                    e[9 if p_conf[j] else 8] += 1
        n += 1
    print(f"{exp}: {n} val images, global post-process thr={best[0]} md={best[1]} ({device})")
    return combos, per_img, err


def k1(combos, per_img, organs_of_img):
    """Global best combo vs per-group best combo (groups = organs_of_img)."""
    tot = sum(c for _, c in per_img)                                   # [n_combo, 2, 3]
    g = int(np.argmax([mf1(tot[i]) for i in range(len(combos))]))
    groups = defaultdict(lambda: 0)
    for org, (_, c) in zip(organs_of_img, per_img):
        groups[org] = groups[org] + c
    pick, k1_tot = {}, np.zeros((2, 3), np.int64)
    for org, c in groups.items():
        i = int(np.argmax([mf1(c[j]) for j in range(len(combos))]))
        pick[org] = (combos[i], mf1(c[i]), mf1(c[g]))
        k1_tot += c[i]
    return combos[g], mf1(tot[g]), mf1(k1_tot), pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=["cell_r50bt_s0", "cell_r50bt_s1", "cell_r50bt_s2"])
    ap.add_argument("--config", default="configs/cell_r50bt.yaml")
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--shuffles", type=int, default=20, help="organ-shuffled K1 controls per exp")
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, torch.get_num_threads()))

    k1_rows, err_all, done = [], defaultdict(lambda: np.zeros(10, np.int64)), []
    for exp in args.exps:
        if not (resolve("runs") / exp / "best.pt").exists():
            print(f"skip {exp}: no best.pt")
            continue
        combos, per_img, err = run_exp(exp, args, device)
        done.append(exp)
        for b, v in err.items():
            err_all[b] += v
        organs = [o for o, _ in per_img]
        gbest, g_mf1, k_mf1, pick = k1(combos, per_img, organs)
        rng = np.random.default_rng(0)
        ctrl = [k1(combos, per_img, list(rng.permutation(organs)))[2] - g_mf1 for _ in range(args.shuffles)]
        k1_rows.append({"exp": exp, "global_thr": gbest[0], "global_md": gbest[1], "global_mf1": 100 * g_mf1,
                        "k1_mf1": 100 * k_mf1, "k1_gain": 100 * (k_mf1 - g_mf1),
                        "shuffled_gain_mean": 100 * float(np.mean(ctrl)), "shuffled_gain_sd": 100 * float(np.std(ctrl)),
                        **{f"pick_{o}": f"{p[0][0]}/{p[0][1]}" for o, p in sorted(pick.items())},
                        **{f"gain_{o}": round(100 * (p[1] - p[2]), 2) for o, p in sorted(pick.items())}})

    import csv
    out = resolve("reports")
    out.mkdir(exist_ok=True)
    if k1_rows:
        keys = list(dict.fromkeys(k for r in k1_rows for k in r))
        with open(out / "a2_k1.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(k1_rows)
        print("\n## K1: organ-wise post-process (val, B0)")
        print("| exp | global (thr/md) | global mF1 | K1 mF1 | K1 gain | shuffled-organ gain (mean ± sd) |")
        print("|---|---|---|---|---|---|")
        for r in k1_rows:
            print(f"| {r['exp']} | {r['global_thr']}/{r['global_md']} | {r['global_mf1']:.2f} | {r['k1_mf1']:.2f} | "
                  f"{r['k1_gain']:+.2f} | {r['shuffled_gain_mean']:+.2f} ± {r['shuffled_gain_sd']:.2f} |")
        if len(k1_rows) > 1:
            print(f"| mean | | {np.mean([r['global_mf1'] for r in k1_rows]):.2f} | "
                  f"{np.mean([r['k1_mf1'] for r in k1_rows]):.2f} | {np.mean([r['k1_gain'] for r in k1_rows]):+.2f} | "
                  f"{np.mean([r['shuffled_gain_mean'] for r in k1_rows]):+.2f} |")
        organs = sorted(k[5:] for k in k1_rows[0] if k.startswith("pick_"))
        print("\nper-organ pick (thr/md) and organ mF1 gain over the global pick:")
        print("| exp | " + " | ".join(organs) + " |")
        print("|---|" + "---|" * len(organs))
        for r in k1_rows:
            print(f"| {r['exp']} | " + " | ".join(f"{r.get('pick_' + o, '')} ({r.get('gain_' + o, 0):+.2f})"
                                             for o in organs) + " |")

    if err_all:
        rows = []
        tot_err = sum(int(v[6:].sum()) for v in err_all.values())
        for b in BANDS:
            v = err_all.get(b)
            if v is None:
                continue
            tc, bc = f1(v[0], v[1], v[2]), f1(v[3], v[4], v[5])
            n_err = int(v[6:].sum())
            rows.append({"band_um": b, "gt_tc": int(v[0] + v[2]), "gt_bc": int(v[3] + v[5]),
                         "f1_tc": 100 * tc, "f1_bc": 100 * bc, "mf1": 50 * (tc + bc),
                         "errors": n_err, "error_share": 100 * n_err / max(tot_err, 1),
                         "missed": int(v[6]), "spurious": int(v[8]), "tc_bc_confused": int(v[7] + v[9]),
                         "confused_share_in_band": 100 * int(v[7] + v[9]) / max(n_err, 1)})
        with open(out / "a2_errors_by_distance.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n## A2-0b: B0 errors by distance to the CA boundary (val, {', '.join(done)} pooled)")
        print("| band (um) | GT TC | GT BC | F1 TC | F1 BC | mF1 | errors | share of all errors | missed | spurious | "
              "TC<->BC confused (share in band) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['band_um']} | {r['gt_tc']} | {r['gt_bc']} | {r['f1_tc']:.1f} | {r['f1_bc']:.1f} | "
                  f"{r['mf1']:.1f} | {r['errors']} | {r['error_share']:.1f}% | {r['missed']} | {r['spurious']} | "
                  f"{r['tc_bc_confused']} ({r['confused_share_in_band']:.0f}%) |")
        near = sum(r["errors"] for r in rows if r["band_um"] in ("-20 to 0", "0 to 20"))
        print(f"\nerrors within +-20 um of the CA boundary: {near} / {tot_err} ({100 * near / max(tot_err, 1):.1f}%)")
    if done:
        print(f"\nwrote {out / 'a2_k1.csv'} and {out / 'a2_errors_by_distance.csv'}")
    else:
        print("no B0 runs found (runs/<exp>/best.pt)")


if __name__ == "__main__":
    main()
