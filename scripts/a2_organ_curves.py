#!/usr/bin/env python
"""A2-0 (no training): per organ, how TC ratio and BC density change with the distance to the CA boundary.

Ground truth only (cell CSV + tissue PNG + metadata), train + val by default (never test).
Each GT cell is mapped into its tissue patch (cell FoV = 256 x 256 px of the 1024^2 tissue image, centred on
patch_x/y_offset), and gets a SIGNED distance to the CA boundary in um: negative inside CA, positive outside.
Cells on UNK pixels are skipped; patches with no CA (or no BG) in the tissue image go to a separate "no boundary" row.
BC density = BC count / area of that distance band inside the cell FoVs (mm^2).
95% CIs: bootstrap over slides within each organ.

    PYTHONPATH=src python scripts/a2_organ_curves.py [--splits train val] [--boot 1000] [--out reports/a2_organ_curves]
Outputs: <out>.csv (organ x band table) and <out>.png (two panels).
"""
import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from ocelot.data.dataset import read_cell_csv
from ocelot.data.labels import CELL_BC, CELL_TC
from ocelot.utils import load_config, resolve

EDGES_UM = [-np.inf, -50, -20, 0, 20, 50, 100, 200, np.inf]
LABELS = ["CA < -50", "-50 to -20", "-20 to 0", "0 to 20", "20 to 50", "50 to 100", "100 to 200", "> 200"]
NO_BOUNDARY = "no boundary"


def signed_distance_px(raw):
    """raw tissue PNG (1 BG, 2 CA, 255 UNK) -> signed distance (px) to the CA/BG boundary; NaN on UNK / undefined."""
    ca, bg = raw == 2, raw == 1
    if not ca.any() or not bg.any():
        return None
    d_out = distance_transform_edt(~ca)   # BG pixel: distance to nearest CA pixel
    d_in = distance_transform_edt(~bg)    # CA pixel: distance to nearest BG pixel
    sd = np.where(ca, -d_in, d_out).astype(np.float32)
    sd[raw == 255] = np.nan
    return sd


def per_sample(root, split, sid, m):
    """-> list of (band, n_tc, n_bc, area_mm2) for one sample."""
    raw = np.array(Image.open(root / f"annotations/{split}/tissue/{sid}.png"))
    raw = raw[..., 0] if raw.ndim == 3 else raw
    pts = read_cell_csv(root / f"annotations/{split}/cell/{sid}.csv")
    size = raw.shape[0]
    cx, cy = m["patch_x_offset"] * size, m["patch_y_offset"] * size
    half = size / 8  # cell FoV = 1/4 of the tissue width
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    w = int(round(2 * half))
    mpp_t = float(m.get("tissue", {}).get("resized_mpp_x") or 0.778)
    sd = signed_distance_px(raw)
    if sd is None:
        n_tc = int((pts[:, 2] == CELL_TC).sum()) if len(pts) else 0
        n_bc = int((pts[:, 2] == CELL_BC).sum()) if len(pts) else 0
        return [(NO_BOUNDARY, n_tc, n_bc, w * w * (mpp_t / 1000) ** 2)]
    fov = sd[y0:y0 + w, x0:x0 + w] * mpp_t  # um
    out = []
    if len(pts):
        tx = np.clip((x0 + pts[:, 0] / 4.0).astype(int), 0, size - 1)
        ty = np.clip((y0 + pts[:, 1] / 4.0).astype(int), 0, size - 1)
        d = sd[ty, tx] * mpp_t
    for lo, hi, lab in zip(EDGES_UM[:-1], EDGES_UM[1:], LABELS):
        area = np.count_nonzero((fov >= lo) & (fov < hi)) * (mpp_t / 1000) ** 2
        if len(pts):
            sel = (d >= lo) & (d < hi)
            n_tc = int((sel & (pts[:, 2] == CELL_TC)).sum())
            n_bc = int((sel & (pts[:, 2] == CELL_BC)).sum())
        else:
            n_tc = n_bc = 0
        out.append((lab, n_tc, n_bc, area))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", default="reports/a2_organ_curves")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # empty bands -> NaN, expected
    if "test" in args.splits:
        raise SystemExit("A2-0 uses train/val only (test stays locked).")
    cfg = load_config(resolve("configs/base.yaml"))
    root = resolve(cfg["data"]["root"])
    pairs = json.loads((root / "metadata.json").read_text())["sample_pairs"]

    # per organ -> per slide -> band -> [tc, bc, area]
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.zeros(3))))
    for sid, m in sorted(pairs.items()):
        if m.get("subset") not in args.splits:
            continue
        for band, n_tc, n_bc, area in per_sample(root, m["subset"], sid, m):
            acc[m["organ"]][m.get("slide_name", sid)][band] += (n_tc, n_bc, area)

    bands = LABELS + [NO_BOUNDARY]
    rng = np.random.default_rng(0)
    rows = []
    for organ in sorted(acc):
        slides = list(acc[organ])
        arr = np.array([[acc[organ][s][b] for b in bands] for s in slides])  # [S, B, 3]
        tot = arr.sum(0)
        boot = arr[rng.integers(0, len(slides), (args.boot, len(slides)))].sum(1)  # [boot, B, 3]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = tot[:, 0] / (tot[:, 0] + tot[:, 1])
            dens = tot[:, 1] / tot[:, 2]
            b_ratio = boot[..., 0] / (boot[..., 0] + boot[..., 1])
            b_dens = boot[..., 1] / boot[..., 2]
        for j, band in enumerate(bands):
            rows.append({"organ": organ, "band_um": band, "slides": len(slides), "n_tc": int(tot[j, 0]),
                         "n_bc": int(tot[j, 1]), "area_mm2": round(float(tot[j, 2]), 4),
                         "tc_ratio": ratio[j], "tc_ratio_lo": np.nanpercentile(b_ratio[:, j], 2.5),
                         "tc_ratio_hi": np.nanpercentile(b_ratio[:, j], 97.5),
                         "bc_per_mm2": dens[j], "bc_per_mm2_lo": np.nanpercentile(b_dens[:, j], 2.5),
                         "bc_per_mm2_hi": np.nanpercentile(b_dens[:, j], 97.5)})

    import pandas as pd
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out.with_suffix(".csv"), index=False, float_format="%.4f")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    x = np.arange(len(LABELS))
    for k, organ in enumerate(sorted(acc)):
        d = df[(df.organ == organ) & (df.band_um != NO_BOUNDARY)]
        off = (k - 2.5) * 0.06
        for a, col in ((ax[0], "tc_ratio"), (ax[1], "bc_per_mm2")):
            y = d[col].to_numpy(float)
            err = np.vstack([y - d[col + "_lo"].to_numpy(float), d[col + "_hi"].to_numpy(float) - y])
            a.errorbar(x + off, y, yerr=np.nan_to_num(err), marker="o", ms=4, capsize=2, label=organ)
    for a, t in ((ax[0], "TC ratio (TC / all cells)"), (ax[1], "BC density (cells / mm²)")):
        a.set_xticks(x, LABELS, rotation=30, ha="right")
        a.axvline(2.5, color="grey", ls="--", lw=1)  # CA boundary between "-20 to 0" and "0 to 20"
        a.set_xlabel("signed distance to CA boundary (µm; negative = inside CA)")
        a.set_title(t)
    ax[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out.with_suffix(".png"), dpi=110)
    print(f"wrote {out.with_suffix('.csv')} and {out.with_suffix('.png')}")
    print(df[df.band_um != NO_BOUNDARY].pivot(index="band_um", columns="organ", values="tc_ratio")
          .reindex(LABELS).round(3).to_string())


if __name__ == "__main__":
    main()
