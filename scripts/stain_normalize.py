#!/usr/bin/env python
"""Stream B-3: Macenko-normalize OCELOT images to one reference sample, offline, same transform for every split.

The reference is a TRAIN sample id: its cell image is the reference for cell FoVs, its tissue image for tissue
FoVs (the two FoVs have different magnification, so they get separate stain references).
Writes  <out>/images/<split>/{cell,tissue}/<id>.jpg  (JPEG q=95) + <out>/macenko.json (reference, stain matrices)
and the train mean/std of the normalized images (macenko.json: train_{cell,tissue}_norm_stats).
Train with:  --opts data.image_root=<out> data.norm=image_root
(data.norm=image_root reads mean/std from <out>/macenko.json; annotations/metadata still come from data.root).

The test split is only processed with --include-test (needed for the final, pre-registered test evaluation:
"train·test 동일 적용"). Normalizing test images uses no test labels.

Usage: python scripts/stain_normalize.py --ref 001 [--out data/macenko_ref001] [--splits train val] [--workers 6]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocelot.data.stain import Macenko  # noqa: E402

_NORMS = {}


def _init(root, ref):
    for kind in ("cell", "tissue"):
        img = np.asarray(Image.open(Path(root) / f"images/train/{kind}/{ref}.jpg").convert("RGB"))
        _NORMS[kind] = Macenko().fit(img)


def _job(a):
    src, dst, kind = a
    img = np.asarray(Image.open(src).convert("RGB"))
    out = _NORMS[kind].transform(img)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(dst, quality=95)
    x = out.reshape(-1, 3).astype(np.float64) / 255.0
    return kind, src.parent.parent.name, x.sum(0), (x ** 2).sum(0), len(x), bool(out is img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data/ocelot2023_v1.0.1/ocelot2023_v1.0.1"))
    ap.add_argument("--ref", required=True, help="train sample id (see reports/stain_stats.md candidates)")
    ap.add_argument("--out", default=None, help="default data/macenko_ref<ref>")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--include-test", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if "test" in args.splits and not args.include_test:
        raise SystemExit("test split is locked: pass --include-test only for the final evaluation")
    root = Path(args.root)
    out = Path(args.out or ROOT / f"data/macenko_ref{args.ref}")
    jobs = [(p, out / f"images/{s}/{k}/{p.name}", k) for s in args.splits for k in ("cell", "tissue")
            for p in sorted((root / f"images/{s}/{k}").glob("*.jpg"))]
    print(f"{len(jobs)} images -> {out}")
    _init(root, args.ref)
    with Pool(args.workers, initializer=_init, initargs=(str(root), args.ref)) as pool:
        res = pool.map(_job, jobs, chunksize=8)
    info = {"ref": args.ref, "splits": args.splits, **{k: _NORMS[k].state() for k in _NORMS}}
    for kind in ("cell", "tissue"):
        r = [x for x in res if x[0] == kind and x[1] == "train"]
        if not r:
            continue
        s, ss, n = sum(x[2] for x in r), sum(x[3] for x in r), sum(x[4] for x in r)
        mean = s / n
        std = np.sqrt(ss / n - mean ** 2)
        info[f"train_{kind}_norm_stats"] = {"mean": [round(float(v), 4) for v in mean],
                                            "std": [round(float(v), 4) for v in std]}
    info["unchanged_images"] = int(sum(x[5] for x in res))  # too little tissue -> left as is
    out.mkdir(parents=True, exist_ok=True)
    (out / "macenko.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if "norm_stats" in k or k == "unchanged_images"}, indent=1))
    print(f"\ntrain with: --opts data.image_root={out} data.norm=image_root")


if __name__ == "__main__":
    main()
