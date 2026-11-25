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
from ocelot.models.ctx_film import model_kwargs
from ocelot.postprocess import cell_probs_to_points

AMP_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}


def make_loader(cfg, split, ids=None, allow_test=False, batch_size=2, augment=False):
    ds = OcelotDataset(split, cfg["task"], cfg["data"], augment=augment, allow_test=allow_test, ids=ids)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=min(4, cfg["data"]["num_workers"]),
                      collate_fn=collate, pin_memory=True)


@torch.no_grad()
def infer(model, loader, task, amp="fp16", device="cuda"):
    """Yield per-image (meta, probs [C,H,W] float16 numpy, target) where target = points (cell) / mask (tissue)."""
    model.eval()
    dt = AMP_DTYPES[amp]
    for b in loader:
        x = b[f"{task}_img"].to(device, non_blocking=True)
        kw = model_kwargs(model, b, device)  # A-2 ctx FiLM inputs ({} for other models)
        with torch.autocast("cuda", dtype=dt, enabled=dt is not None):
            logits = model(x, **kw)
        probs = F.softmax(logits.float(), 1).half().cpu().numpy()
        for n in range(len(x)):
            tgt = b["cell_points"][n].numpy() if task == "cell" else b["tissue_mask"][n].numpy()
            yield b["meta"][n], probs[n], tgt


def cell_metrics(cache, min_distance, threshold_abs, by_organ=False):
    """cache: list of (meta, probs, gt_points)."""
    total = CellF1()
    organs = collections.defaultdict(CellF1)
    preds = []
    for meta, probs, gt in cache:
        p = cell_probs_to_points(probs, min_distance, threshold_abs)
        preds.append(p)
        total.update(p, gt)
        if by_organ:
            organs[meta["organ"]].update(p, gt)
    res = total.compute()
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
        for _, probs, gt in infer(model, loader, task, amp, device):
            m.update(cell_probs_to_points(probs, cfg["eval"]["min_distance"], cfg["eval"]["threshold_abs"]), gt)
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


def save_preds(cache, task, out):
    """Raw (pre-post-process) probabilities for later re-evaluation without retraining.

    One compressed npz per image: `probs` float16 [C', H, W] with C' = (TC, BC) for cell (bg = 1 - sum)
    and (CA,) for tissue (BG = 1 - CA), plus `organ`. Image id = file stem.
    """
    out.mkdir(parents=True, exist_ok=True)
    for meta, probs, _ in cache:
        np.savez_compressed(out / f"{meta['id']}.npz", probs=probs[1:].astype(np.float16), organ=meta["organ"])
    print(f"saved {len(cache)} {task} prob maps -> {out}")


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
    ap.add_argument("--save-preds", action="store_true",
                    help="save per-image fp16 probs to runs/<exp>/preds_<split>/ (cell: TC,BC; tissue: CA)")
    ap.add_argument("--diagnostics", action="store_true",
                    help="cell: B-0 diagnostics (FP_BC decomposition, per organ, per CA-boundary distance bin) "
                         "-> eval_<split>/diagnostics.{json,md}")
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
    cache = list(infer(model, loader, task, cfg["train"].get("amp", "fp16")))
    result = {"exp": cfg["exp_name"], "split": args.split, "epoch": ck.get("epoch"),
              "aug_version": cfg["data"].get("aug_version", "v1")}
    if args.save_preds:
        save_preds(cache, task, run / f"preds_{args.split}")

    if task == "cell":
        md, th = cfg["eval"]["min_distance"], cfg["eval"]["threshold_abs"]
        best_pp_path = run / "postprocess.json"
        if args.sweep:
            rows = []
            for t in cfg["eval"]["sweep_thresholds"]:
                for d in cfg["eval"]["sweep_min_distances"]:
                    r, _ = cell_metrics(cache, d, t)
                    rows.append({"threshold_abs": t, "min_distance": d, **{k: r[k] for k in
                                 ("mf1", "f1_tc", "f1_bc", "precision_tc", "recall_tc", "precision_bc", "recall_bc")}})
                    print(f"th={t} md={d}: mF1={r['mf1']:.4f}")
            import pandas as pd
            pd.DataFrame(rows).to_csv(out / "sweep.csv", index=False)
            best = max(rows, key=lambda r: r["mf1"])
            md, th = best["min_distance"], best["threshold_abs"]
            best_pp_path.write_text(json.dumps({"min_distance": md, "threshold_abs": th, "tuned_on": "val"}, indent=1))
            print(f"best post-process: min_distance={md} threshold_abs={th} (saved {best_pp_path})")
        elif best_pp_path.exists():
            pp = json.loads(best_pp_path.read_text())
            md, th = pp["min_distance"], pp["threshold_abs"]
        res, preds = cell_metrics(cache, md, th, by_organ=True)
        result.update({"min_distance": md, "threshold_abs": th, **res})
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

    if args.diagnostics:
        if task != "cell":
            print("--diagnostics is cell-only; skipped")
        else:
            from ocelot.metrics.diagnostics import CellDiagnostics, diagnostics_to_markdown, jsonable, load_contexts
            ctx = load_contexts(resolve(cfg["data"]["root"]), args.split, [m["id"] for m, _, _ in cache])
            diag = CellDiagnostics()
            for (meta, _, gt), p in zip(cache, preds):
                diag.update(p, gt, organ=meta["organ"], context=ctx[meta["id"]])
            dres = diag.to_dict()
            (out / "diagnostics.json").write_text(json.dumps(jsonable(dres), indent=1))
            report = diagnostics_to_markdown(dres, f"{cfg['exp_name']} ({args.split}, thr={th}, min_dist={md})")
            (out / "diagnostics.md").write_text(report)
            print(report)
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
