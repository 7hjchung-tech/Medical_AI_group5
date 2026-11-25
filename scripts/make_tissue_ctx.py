"""A-2 ctx: build the cell-FoV tissue-context maps (src/ocelot/data/tissue_ctx.py) for train + val.

  --source gt   oracle: from the GT tissue masks (upper bound only; never a deployable model)
  --source oof  train: out-of-fold CA prob of the 5 fold tissue models (runs/<fold_prefix>{0..4}, fold i predicts its
                held-out fold i); val: CA prob of the tissue model trained on all of train (--full)

Writes data/ctx/<name>/{train,val}/<id>.npy (float16 [7, 256, 256]) and data/ctx/<name>/summary.json
(tissue mIoU of the CA maps that went in, per split: OOF train should be close to val, not ~train-fit).
Test split is never touched.

  PYTHONPATH=src python3 scripts/make_tissue_ctx.py --source oof
  PYTHONPATH=src python3 scripts/make_tissue_ctx.py --source gt
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from PIL import Image

from ocelot.data import labels as L
from ocelot.data import tissue_ctx as T
from ocelot.data.folds import train_folds
from ocelot.engine.evaluate import infer, make_loader
from ocelot.metrics.tissue_miou import TissueIoU
from ocelot.models.build import build_model
from ocelot.utils import load_config, resolve


def _work(args):
    p_ca, offset, mpp, path = args
    np.save(path, T.cell_fov_context(p_ca, offset, mpp))


def predict(exp, split, ids):
    """CA prob maps of runs/<exp>/best.pt for `ids` -> {id: (p_ca float32 [1024², ], gt mask)}."""
    cfg = load_config(resolve("runs") / exp / "config.yaml")
    model = build_model(cfg, pretrained=False).cuda()
    model.load_state_dict(torch.load(resolve("runs") / exp / "best.pt", map_location="cpu", weights_only=False)["model"])
    out = {}
    for meta, probs, gt in infer(model, make_loader(cfg, split, ids=ids), "tissue", cfg["train"].get("amp", "fp16")):
        out[meta["id"]] = (probs[L.TISSUE_CA].astype(np.float32), gt)
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["gt", "oof"], required=True)
    ap.add_argument("--name", default=None, help="output name (default: gt / oof_r50bt_frz_aug2)")
    ap.add_argument("--fold-prefix", default="tissue_r50bt_frz_aug2_f")
    ap.add_argument("--full", default="tissue_r50bt_frz_aug2_scr", help="tissue model for val (oof source)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    name = args.name or ("gt" if args.source == "gt" else "oof_r50bt_frz_aug2")
    root = resolve(load_config("configs/base.yaml")["data"]["root"])
    meta = json.loads((root / "metadata.json").read_text())["sample_pairs"]
    out_root = resolve("data/ctx") / name
    summary = {"source": args.source, "channels": list(T.CHANNELS)}
    if args.source == "oof":
        summary.update(full=args.full, folds=[f"{args.fold_prefix}{i}" for i in range(args.k)], fold_seed=args.fold_seed)

    for split in ("train", "val"):
        (out_root / split).mkdir(parents=True, exist_ok=True)
        ids = sorted(p.stem for p in (root / f"images/{split}/cell").glob("*.jpg"))
        if args.source == "gt":
            maps = {}
            for i in ids:
                m = L.tissue_raw_to_internal(np.array(Image.open(root / f"annotations/{split}/tissue/{i}.png")))
                maps[i] = (T.gt_ca_prob(m), m)
        elif split == "train":
            maps = {}
            for f, held in enumerate(train_folds(root, args.k, args.fold_seed)):
                maps.update(predict(f"{args.fold_prefix}{f}", "train", held))
                print(f"fold {f}: {len(held)} held-out train images predicted", flush=True)
        else:
            maps = predict(args.full, "val", ids)
        assert sorted(maps) == ids, "every image needs exactly one CA map"
        iou = TissueIoU()
        for i in ids:
            iou.update((maps[i][0] > 0.5).astype(np.int64), maps[i][1])
        summary[f"{split}_ca_map_miou"] = iou.compute()["miou"]
        jobs = [(maps[i][0], (meta[i]["patch_x_offset"], meta[i]["patch_y_offset"]),
                 float(meta[i]["tissue"]["resized_mpp_x"]), out_root / split / f"{i}.npy") for i in ids]
        with ProcessPoolExecutor(args.workers) as ex:
            list(ex.map(_work, jobs, chunksize=4))
        print(f"{split}: {len(ids)} maps -> {out_root / split}  (CA map mIoU {summary[f'{split}_ca_map_miou']:.4f})",
              flush=True)
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
