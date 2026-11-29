#!/usr/bin/env python
"""Experiment B step 1 (no training): val context maps from the full tissue model with 8-view TTA
(4 rotations x horizontal flip, softmax averaged after undoing each view). Same map recipe as make_tissue_ctx.py.
Writes data/ctx/<name>/val/<id>.npy + summary.json (CA-map mIoU without / with TTA). Train maps are not touched,
so the cell models see a slightly different map quality than in training (that is what step 1 tests).

    PYTHONPATH=src python3 scripts/a2x_ctxtta.py --full tissue_r50bt_frz_scr --name oof_r50bt_frz_ttaval
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from ocelot.data import labels as L
from ocelot.data import tissue_ctx as T
from ocelot.engine.evaluate import AMP_DTYPES, make_loader
from ocelot.metrics.tissue_miou import TissueIoU
from ocelot.models.build import build_model
from ocelot.utils import load_config, resolve

TRANSFORMS = [(k, f) for f in (False, True) for k in range(4)]


def fwd(t, x):
    k, f = t
    return torch.rot90(x.flip(-1) if f else x, k, dims=(-2, -1))


def inv(t, y):
    k, f = t
    y = torch.rot90(y, -k, dims=(-2, -1))
    return y.flip(-1) if f else y


def _work(args):
    p_ca, offset, mpp, path = args
    np.save(path, T.cell_fov_context(p_ca, offset, mpp))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default="tissue_r50bt_frz_scr")
    ap.add_argument("--name", default="oof_r50bt_frz_ttaval")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config(resolve("runs") / args.full / "config.yaml")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, pretrained=False).to(dev).eval()
    model.load_state_dict(torch.load(resolve("runs") / args.full / "best.pt", map_location="cpu", weights_only=False)["model"])
    dt = AMP_DTYPES[cfg["train"].get("amp", "fp16")] if dev == "cuda" else None
    root = resolve(cfg["data"]["root"])
    meta = json.loads((root / "metadata.json").read_text())["sample_pairs"]
    out_root = resolve("data/ctx") / args.name
    (out_root / "val").mkdir(parents=True, exist_ok=True)
    iou0, iou8 = TissueIoU(), TissueIoU()
    jobs = []
    for b in make_loader(cfg, "val"):
        x = b["tissue_img"].to(dev, non_blocking=True)
        acc, first = None, None
        for t in TRANSFORMS:
            with torch.autocast("cuda", dtype=dt, enabled=dt is not None):
                logits = model(fwd(t, x))
            p = inv(t, F.softmax(logits.float(), 1))
            first = p if first is None else first
            acc = p if acc is None else acc + p
        acc = acc / len(TRANSFORMS)
        for n in range(len(x)):
            sid = b["meta"][n]["id"]
            gt = b["tissue_mask"][n].numpy()
            p0 = first[n, L.TISSUE_CA].half().float().cpu().numpy()
            p8 = acc[n, L.TISSUE_CA].half().float().cpu().numpy()
            iou0.update((p0 > 0.5).astype(np.int64), gt)
            iou8.update((p8 > 0.5).astype(np.int64), gt)
            m = meta[sid]
            jobs.append((p8, (m["patch_x_offset"], m["patch_y_offset"]), float(m["tissue"]["resized_mpp_x"]),
                         out_root / "val" / f"{sid}.npy"))
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(_work, jobs, chunksize=4))
    s = {"source": "full tissue model + 8-view TTA (val only)", "full": args.full, "channels": list(T.CHANNELS),
         "val_ca_map_miou_no_tta": iou0.compute()["miou"], "val_ca_map_miou": iou8.compute()["miou"]}
    (out_root / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1), flush=True)


if __name__ == "__main__":
    main()
