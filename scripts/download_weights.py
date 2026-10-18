#!/usr/bin/env python
"""Download Lunit SSL pretrained weights (non-commercial, research only) into weights/.

URLs from https://github.com/lunit-io/benchmark-ssl-pathology README (checked 2026-10-18).
Usage: python scripts/download_weights.py [--keys BT MoCoV2 SwAV]
"""
import argparse
import urllib.request
from pathlib import Path

URL_PREFIX = "https://github.com/lunit-io/benchmark-ssl-pathology/releases/download/pretrained-weights"
FILES = {
    "BT": "bt_rn50_ep200.torch",
    "MoCoV2": "mocov2_rn50_ep200.torch",
    "SwAV": "swav_rn50_ep200.torch",
    "DINO_p16": "dino_vit_small_patch16_ep200.torch",
    "DINO_p8": "dino_vit_small_patch8_ep200.torch",
}
ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", nargs="+", default=["BT"], choices=list(FILES))
    ap.add_argument("--out", default=str(ROOT / "weights"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in args.keys:
        dst = out / FILES[k]
        if dst.exists():
            print(f"exists {dst}")
            continue
        print(f"downloading {k} -> {dst}")
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(f"{URL_PREFIX}/{FILES[k]}", tmp)
        tmp.rename(dst)
        print(f"  {dst.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
