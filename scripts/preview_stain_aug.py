#!/usr/bin/env python
"""Visual sanity check for Stream B augmentations: for a few TRAIN cell images, show
original | color jitter (baseline) | strong jitter | HED light | HED strong | RandStainNA | Macenko (if given).
Look at it before training: an augmentation that produces non-H&E colours is too strong.

Usage: python scripts/preview_stain_aug.py [--ids 001 050 200] [--macenko-root data/macenko_refA]
       -> reports/figures/stain_aug_preview.jpg
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocelot.data.stain import HEDJitter, RandStainNA, load_randstainna_stats  # noqa: E402


def jitter(img, rng, b, c, s, h):
    import torch
    import torchvision.transforms.v2 as T
    x = torch.from_numpy(img).permute(2, 0, 1).float() / 255
    torch.manual_seed(int(rng.integers(1 << 30)))
    x = T.ColorJitter(b, c, s, h)(x)
    return (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data/ocelot2023_v1.0.1/ocelot2023_v1.0.1"))
    ap.add_argument("--ids", nargs="+", default=None)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--macenko-root", default=None)
    ap.add_argument("--stats", default="configs/stain/randstainna_train.yaml")
    args = ap.parse_args()
    root = Path(args.root)
    ids = args.ids or [p.stem for p in sorted((root / "images/train/cell").glob("*.jpg"))][::97][:args.n]
    rng = np.random.default_rng(0)
    stats_path = ROOT / args.stats
    rsn = RandStainNA(load_randstainna_stats(stats_path)["cell"], p=1.0) if stats_path.exists() else None
    cols = {"original": lambda x: x,
            "jitter (v1)": lambda x: jitter(x, rng, 0.2, 0.2, 0.2, 0.02),
            "jitter strong": lambda x: jitter(x, rng, 0.35, 0.35, 0.35, 0.08),
            "HED light": lambda x: HEDJitter(1.0, 0.05, 0.01)(x, rng),
            "HED strong": lambda x: HEDJitter(1.0, 0.2, 0.03)(x, rng)}
    if rsn:
        cols["RandStainNA"] = lambda x: rsn(x, rng)
    rows = []
    for i in ids:
        img = np.asarray(Image.open(root / f"images/train/cell/{i}.jpg").convert("RGB"))[:args.crop, :args.crop]
        tiles = [fn(img) for fn in cols.values()]
        if args.macenko_root:
            m = Path(args.macenko_root) / f"images/train/cell/{i}.jpg"
            tiles.append(np.asarray(Image.open(m).convert("RGB"))[:args.crop, :args.crop])
        rows.append(np.concatenate(tiles, 1))
    names = list(cols) + (["Macenko"] if args.macenko_root else [])
    out = ROOT / "reports/figures/stain_aug_preview.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, 0)).save(out, quality=90)
    print(f"columns: {' | '.join(names)}\nrows: {ids}\n-> {out}")


if __name__ == "__main__":
    main()
