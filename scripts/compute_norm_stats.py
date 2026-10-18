#!/usr/bin/env python
"""Compute RGB mean/std (0-1 scale) of TRAIN cell and tissue images and write them into configs/base.yaml
(data.norm_stats.train_cell / train_tissue). Only the train split is read.

Usage: python scripts/compute_norm_stats.py [--no-write]
"""
import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def stats(files):
    s = np.zeros(3)
    ss = np.zeros(3)
    n = 0
    for f in files:
        x = np.asarray(Image.open(f).convert("RGB"), dtype=np.float64).reshape(-1, 3) / 255.0
        s += x.sum(0)
        ss += (x ** 2).sum(0)
        n += len(x)
    mean = s / n
    std = np.sqrt(ss / n - mean ** 2)
    return [round(float(v), 4) for v in mean], [round(float(v), 4) for v in std]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data/ocelot2023_v1.0.1/ocelot2023_v1.0.1"))
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    cfg_path = ROOT / "configs" / "base.yaml"
    text = cfg_path.read_text()
    for kind in ("cell", "tissue"):
        mean, std = stats(sorted((Path(args.root) / f"images/train/{kind}").glob("*.jpg")))
        print(f"train_{kind}: mean={mean} std={std}")
        line = f"train_{kind}: {{mean: {mean}, std: {std}}}"
        text = re.sub(rf"train_{kind}: \{{[^}}]*\}}", line, text, count=1)
    if not args.no_write:
        cfg_path.write_text(text)
        print(f"updated {cfg_path}")


if __name__ == "__main__":
    main()
