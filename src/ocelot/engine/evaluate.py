"""Validation: inference, metrics, cell post-process sweep, per-organ metrics, qualitative figures.

CLI (val only by default; test requires --allow-test):
    PYTHONPATH=src python -m ocelot.engine.evaluate --config configs/cell_r50bt.yaml [--sweep] [--figures]
Outputs go to runs/<exp>/eval_<split>/ and reports/figures/.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ocelot.data.dataset import OcelotDataset, collate
from ocelot.data.labels import IGNORE_INDEX
from ocelot.metrics.cell_f1 import CellF1
from ocelot.metrics.tissue_miou import TissueIoU
from ocelot.postprocess import cell_probs_to_points

AMP_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}


def make_loader(cfg, split, ids=None, allow_test=False, batch_size=2, augment=False):
    ds = OcelotDataset(split, cfg["task"], cfg["data"], augment=augment, allow_test=allow_test, ids=ids)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=min(4, cfg["data"]["num_workers"]),
                      collate_fn=collate, pin_memory=True)


def _predict_probs(model, x, task, amp, split_head=False, tta=False):
    dt = AMP_DTYPES[amp]
    transforms = [(False, 0)]
    if tta:
        transforms = [(flip, k) for flip in (False, True) for k in range(4)]
    probs = []
    for flip, k in transforms:
        z = torch.flip(x, [-1]) if flip else x
        z = torch.rot90(z, k, (-2, -1))
        with torch.autocast("cuda", dtype=dt, enabled=dt is not None):
            logits = model(z)
        if split_head:
            obj = torch.sigmoid(logits[:, :1].float())
            cls = F.softmax(logits[:, 1:].float(), 1)
            # Keep cell presence and conditional class probabilities separate in the cached map.
            p = torch.cat([1 - obj, cls], 1)
        else:
            p = F.softmax(logits.float(), 1)
        p = torch.rot90(p, -k, (-2, -1))
        if flip:
            p = torch.flip(p, [-1])
        probs.append(p)
    return torch.stack(probs).mean(0).half().cpu().numpy()


@torch.no_grad()
def infer(model, loader, task, amp="fp16", device="cuda", cfg=None, tta=False):
    """Yield per-image (meta, probs [C,H,W] float16 numpy, target) where target = points (cell) / mask (tissue)."""
    model.eval()
    split_head = bool(cfg and task == "cell" and cfg["model"].get("cell_head") == "split")
    for b in loader:
        x = b[f"{task}_img"].to(device, non_blocking=True)
        probs = _predict_probs(model, x, task, amp, split_head, tta)
        for n in range(len(x)):
            tgt = b["cell_points"][n].numpy() if task == "cell" else b["tissue_mask"][n].numpy()
            yield b["meta"][n], probs[n], tgt


def cell_metrics(cache, min_distance, threshold_abs, by_organ=False, class_thresholds=None,
                 confidence_mode="class"):
    """cache: list of (meta, probs, gt_points)."""
    total = CellF1()
    organs = collections.defaultdict(CellF1)
    preds = []
    for meta, probs, gt in cache:
        p = cell_probs_to_points(probs, min_distance, threshold_abs, class_thresholds, confidence_mode)
        preds.append(p)
        total.update(p, gt)
        if by_organ:
            organs[meta["organ"]].update(p, gt)
    res = total.compute()
    det_tp = det_fp = det_gt = cls_correct = cls_n = 0
    for _, probs, gt in cache:
        pred = cell_probs_to_points(probs, min_distance, threshold_abs, class_thresholds, confidence_mode)
        # Greedy class-agnostic matching for localization; then score labels on matched pairs.
        if len(pred) and len(gt):
            dist = np.linalg.norm(pred[:, None, :2] - gt[None, :, :2], axis=2)
            available = np.ones(len(gt), dtype=bool)
            # Localization matching is ordered by cell-presence score, independent of class confidence.
            px = pred[:, 0].astype(int)
            py = pred[:, 1].astype(int)
            det_conf = 1.0 - probs[0, py, px]
            order = np.argsort(-det_conf.astype(np.float32))
            for pi in order:
                candidates = np.flatnonzero((dist[pi] <= 15) & available)
                if len(candidates):
                    gi = candidates[np.argmin(dist[pi, candidates])]
                    available[gi] = False
                    det_tp += 1
                    cls_n += 1
                    cls_correct += int(pred[pi, 2] == gt[gi, 2])
                else:
                    det_fp += 1
        else:
            det_fp += len(pred)
        det_gt += len(gt)
    precision = det_tp / (det_tp + det_fp + 1e-7)
    recall = det_tp / (det_gt + 1e-7)
    res.update({"detection_precision": precision, "detection_recall": recall,
                "detection_f1": 2 * precision * recall / (precision + recall + 1e-7),
                "matched_class_accuracy": cls_correct / max(cls_n, 1), "matched_class_count": cls_n})
    if by_organ:
        res["by_organ"] = {o: m.compute() for o, m in sorted(organs.items())}
    return res, preds


def tissue_metrics(cache, by_organ=False):
    total = TissueIoU()
    organs = collections.defaultdict(TissueIoU)
    preds = []
    for meta, probs, gt in cache:
        p = probs.argmax(0).astype(np.uint8)
        preds.append(p)
        total.update(p, gt)
        if by_organ:
            organs[meta["organ"]].update(p, gt)
    res = total.compute()
    if by_organ:
        res["by_organ"] = {o: m.compute() for o, m in sorted(organs.items())}
    return res, preds


def evaluate(model, loader, cfg, device="cuda"):
    """Quick validation used during training (cell: current post-process params)."""
    task = cfg["task"]
    amp = cfg["train"].get("amp", "fp16")
    if task == "cell":
        m = CellF1()
        for _, probs, gt in infer(model, loader, task, amp, device, cfg):
            mode = "objectness" if cfg["model"].get("cell_head") == "split" else "class"
            m.update(cell_probs_to_points(probs, cfg["eval"]["min_distance"], cfg["eval"]["threshold_abs"],
                                          cfg["eval"].get("class_thresholds"), mode), gt)
        return m.compute()
    m = TissueIoU()
    for _, probs, gt in infer(model, loader, task, amp, device):
        m.update(probs.argmax(0), gt)
    return m.compute()


# ---------------------------------------------------------------- figures
def _rgb(ds, split, meta, kind):
    from PIL import Image
    return np.array(Image.open(ds.root / f"images/{split}/{kind}/{meta['id']}.jpg").convert("RGB"))


def match_labels(pred, gt, cutoff=15):
    """Per-point TP/FP/FN labels using the same greedy rule as the metric (for drawing only)."""
    pred_lab = np.zeros(len(pred), bool)
    gt_lab = np.zeros(len(gt), bool)
    for c in (1, 2):
        pi = np.nonzero(pred[:, 2] == c)[0]
        gi = np.nonzero(gt[:, 2] == c)[0]
        if len(pi) == 0 or len(gi) == 0:
            continue
        d = np.linalg.norm(pred[pi, None, :2].astype(np.float32) - gt[None, gi, :2].astype(np.float32), axis=2)
        ok = d <= cutoff
        for p in np.argsort(-pred[pi, 3].astype(np.float32)):
            nb = ok[p].nonzero()[0]
            if len(nb):
                g = nb[np.argmin(d[p, nb])]
                pred_lab[pi[p]] = gt_lab[gi[g]] = True
                ok[:, g] = False
    return pred_lab, gt_lab


def save_cell_figure(img, pred, gt, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tp, gt_hit = match_labels(pred, gt)
    fig, ax = plt.subplots(1, 2, figsize=(16, 8.4))
    ax[0].imshow(img)
    ax[0].set_title("image")
    ax[1].imshow(img)
    for c, mk in ((1, "o"), (2, "^")):  # TC circle, BC triangle
        sel = pred[:, 2] == c
        ax[1].scatter(pred[sel & tp, 0], pred[sel & tp, 1], s=22, marker=mk, facecolors="none", edgecolors="lime", lw=1.3)
        ax[1].scatter(pred[sel & ~tp, 0], pred[sel & ~tp, 1], s=22, marker=mk, facecolors="none", edgecolors="red", lw=1.3)
        g = gt[:, 2] == c
        ax[1].scatter(gt[g & ~gt_hit, 0], gt[g & ~gt_hit, 1], s=22, marker=mk, facecolors="none", edgecolors="yellow", lw=1.3)
    ax[1].set_title(f"{title}\nTP green / FP red / FN yellow — TC ○, BC △")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=70, bbox_inches="tight")
    plt.close(fig)


def save_tissue_figure(img, gt, pred, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#3b78d8", "#e8742c", "#9a9a9a"])  # BG, CA, UNK
    g = np.where(gt == IGNORE_INDEX, 2, gt)
    p = np.where(gt == IGNORE_INDEX, 2, pred)  # UNK shown grey in pred too (not scored)
    fig, ax = plt.subplots(1, 3, figsize=(21, 7.4))
    ax[0].imshow(img)
    ax[1].imshow(g, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    ax[2].imshow(p, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    for a, t in zip(ax, ("image", "GT (blue BG, orange CA, grey UNK)", f"pred — {title}")):
        a.set_title(t)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=60, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- CLI
def main():
    from ocelot.models.build import build_model
    from ocelot.utils import load_config, resolve

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--ckpt", default=None, help="default runs/<exp>/best.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="cell: tune threshold_abs × min_distance on val")
    ap.add_argument("--figures", type=int, default=3, help="n best + n worst examples (0 = none)")
    ap.add_argument("--tta", action="store_true", help="average predictions over flips and 90-degree rotations")
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("Test evaluation is locked. Use --allow-test only for the final evaluation.")
    if args.sweep and args.split != "val":
        raise SystemExit("Post-process tuning is only allowed on val.")

    cfg = load_config(args.config, args.opts)
    run = resolve("runs") / cfg["exp_name"]
    out = run / f"eval_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(cfg, pretrained=False).cuda()
    ck = torch.load(args.ckpt or run / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"loaded {args.ckpt or run / 'best.pt'} (epoch {ck.get('epoch')})")
    loader = make_loader(cfg, args.split, allow_test=args.allow_test)
    task = cfg["task"]
    cache = list(infer(model, loader, task, cfg["train"].get("amp", "fp16"), cfg=cfg, tta=args.tta))
    result = {"exp": cfg["exp_name"], "split": args.split, "epoch": ck.get("epoch"), "tta": args.tta}

    if task == "cell":
        md, th = cfg["eval"]["min_distance"], cfg["eval"]["threshold_abs"]
        class_th = cfg["eval"].get("class_thresholds")
        confidence_mode = "objectness" if cfg["model"].get("cell_head") == "split" else "class"
        best_pp_path = run / "postprocess.json"
        if args.sweep:
            rows = []
            class_candidates = cfg["eval"].get("sweep_class_thresholds", [class_th]) if class_th is None else [class_th]
            for cth in class_candidates:
                for t in cfg["eval"]["sweep_thresholds"]:
                    for d in cfg["eval"]["sweep_min_distances"]:
                        r, _ = cell_metrics(cache, d, t, class_thresholds=cth,
                                            confidence_mode=confidence_mode)
                        rows.append({"threshold_abs": t, "min_distance": d, "class_thresholds": json.dumps(cth), **{k: r[k] for k in
                                     ("mf1", "f1_tc", "f1_bc", "precision_tc", "recall_tc", "precision_bc", "recall_bc",
                                      "detection_f1", "matched_class_accuracy")}})
                        print(f"th={t} md={d} classes={cth}: mF1={r['mf1']:.4f} BC-P={r['precision_bc']:.4f}")
            import pandas as pd
            pd.DataFrame(rows).to_csv(out / "sweep.csv", index=False)
            best = max(rows, key=lambda r: r["mf1"])
            md, th = best["min_distance"], best["threshold_abs"]
            class_th = json.loads(best["class_thresholds"])
            best_pp_path.write_text(json.dumps({"min_distance": md, "threshold_abs": th,
                                               "class_thresholds": class_th, "tuned_on": "val"}, indent=1))
            print(f"best post-process: min_distance={md} threshold_abs={th} (saved {best_pp_path})")
        elif best_pp_path.exists():
            pp = json.loads(best_pp_path.read_text())
            md, th = pp["min_distance"], pp["threshold_abs"]
            class_th = pp.get("class_thresholds", class_th)
        res, preds = cell_metrics(cache, md, th, by_organ=True, class_thresholds=class_th,
                                  confidence_mode=confidence_mode)
        result.update({"min_distance": md, "threshold_abs": th, "class_thresholds": class_th, **res})
        # per-image score for picking examples
        per_img = []
        for (meta, _, gt), p in zip(cache, preds):
            r = CellF1()
            r.update(p, gt)
            per_img.append(r.compute()["mf1"])
    else:
        res, preds = tissue_metrics(cache, by_organ=True)
        result.update(res)
        per_img = []
        for (_, _, gt), p in zip(cache, preds):
            m = TissueIoU()
            m.update(p, gt)
            per_img.append(m.compute()["miou"])
        per_img = [v if np.isfinite(v) else 0.0 for v in per_img]

    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "by_organ"}, indent=1))

    if args.figures:
        figdir = resolve("reports/figures")
        figdir.mkdir(parents=True, exist_ok=True)
        order = np.argsort(per_img)
        picks = [("best", i) for i in order[::-1][:args.figures]] + [("worst", i) for i in order[:args.figures]]
        for tag, i in picks:
            meta, _, gt = cache[i]
            img = _rgb(loader.dataset, args.split, meta, task)
            title = f"{cfg['exp_name']} {meta['id']} ({meta['organ']}) score={per_img[i]:.3f}"
            path = figdir / f"{cfg['exp_name']}_{tag}_{meta['id']}.jpg"
            if task == "cell":
                save_cell_figure(img, preds[i], gt, path, title)
            else:
                save_tissue_figure(img, gt, preds[i], path, title)
        print(f"figures -> {figdir}")


if __name__ == "__main__":
    main()
