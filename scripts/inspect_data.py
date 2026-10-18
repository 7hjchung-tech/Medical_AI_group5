#!/usr/bin/env python
"""Step 3: verify OCELOT structure from the actual files and write reports/data_report.md + figures.

Usage: python scripts/inspect_data.py [--root data/ocelot2023_v1.0.1/ocelot2023_v1.0.1]
Test split: only file counts / formats are inspected (no label statistics are reported).
"""
import argparse
import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["train", "val", "test"]


def read_csv(p):
    txt = p.read_text().strip()
    if not txt:
        return np.zeros((0, 3), dtype=np.int64)
    return np.array([[int(v) for v in l.split(",")] for l in txt.splitlines()], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data/ocelot2023_v1.0.1/ocelot2023_v1.0.1"))
    ap.add_argument("--n-fig", type=int, default=6)
    args = ap.parse_args()
    root = Path(args.root)
    meta = json.loads((root / "metadata.json").read_text())
    pairs = meta["sample_pairs"]
    figdir = ROOT / "reports" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    R = ["# OCELOT data report\n", f"Root: `{root.relative_to(ROOT)}`\n"]
    R.append("## Differences vs. the task instructions (actual files win)\n")
    R.append("- **test split has 126 pairs, not 130**: v1.0.1 excluded test cases 586, 589, 609, 615 "
             "(metadata `version_log`).")
    R.append("- The zip extracts into a nested dir `data/ocelot2023_v1.0.1/ocelot2023_v1.0.1/`.")
    R.append("- License in metadata is **CC BY-NC 4.0** (instructions said CC BY-NC-SA).")
    R.append("- Actual resized MPP: cell ≈ 0.194, tissue ≈ 0.778 (instructions: 0.2 / 0.8). "
             "Disk radius 7 px ≈ 1.36 µm; official eval radius is in px (see metrics).")
    R.append("- Cell CSV class: 1 = BC, 2 = TC (matches instructions; opposite of the paper's seg-map TC=1,BC=2). "
             "Internal ids remapped in `src/ocelot/data/labels.py`.")
    R.append("- Tissue PNG values: 1 = BG, 2 = CA, 255 = UNK (matches instructions).")
    R.append("- `patch_x_offset/patch_y_offset` = relative **center** of the cell FoV in the tissue patch "
             "(field_description + verified numerically below).")
    R.append("- Lunit repo README publishes no normalization mean/std → only `train` (default) and `imagenet` "
             "options in configs/base.yaml.\n")

    R.append("## metadata.json\n")
    R.append(f"Top-level keys: `{list(meta)}`\n")
    R.append("label_info:\n```json\n" + json.dumps(meta["label_info"], indent=1) + "\n```\n")
    R.append(f"version_log: {meta['general_info']['version_log']}\n")
    R.append(f"license: {meta['general_info']['license'][:90]}...\n")
    ex = next(iter(pairs.items()))
    R.append(f"Per-sample keys: `{list(ex[1])}`; cell/tissue keys: `{list(ex[1]['cell'])}`\n")
    R.append("Example (" + ex[0] + "):\n```json\n" + json.dumps(ex[1], indent=1) + "\n```\n")

    # offset semantics: compare with WSI coordinates
    err_c, err_tl, ratios = [], [], []
    for v in pairs.values():
        c, t = v["cell"], v["tissue"]
        W, H = t["x_end"] - t["x_start"], t["y_end"] - t["y_start"]
        cx = ((c["x_start"] + c["x_end"]) / 2 - t["x_start"]) / W
        cy = ((c["y_start"] + c["y_end"]) / 2 - t["y_start"]) / H
        err_c.append(max(abs(cx - v["patch_x_offset"]), abs(cy - v["patch_y_offset"])))
        err_tl.append(abs((c["x_start"] - t["x_start"]) / W - v["patch_x_offset"]))
        ratios.append((c["x_end"] - c["x_start"]) / W)
    off = np.array([[v["patch_x_offset"], v["patch_y_offset"]] for v in pairs.values()])
    R.append("### Offset semantics (verified against WSI coords)\n")
    R.append(f"- max |cell-center − offset| = {max(err_c):.5f}; |cell-top-left − offset| ≈ {np.mean(err_tl):.3f} "
             f"→ **offset = relative CENTER** of the cell patch in the tissue patch.")
    R.append(f"- cell FoV / tissue FoV width ratio: {min(ratios):.4f}–{max(ratios):.4f} (≈ 1/4 → 256×256 px in tissue)")
    R.append(f"- offset range x {off[:, 0].min():.3f}–{off[:, 0].max():.3f}, y {off[:, 1].min():.3f}–{off[:, 1].max():.3f}")
    mc = [v["cell"]["resized_mpp_x"] for v in pairs.values()]
    mt = [v["tissue"]["resized_mpp_x"] for v in pairs.values()]
    R.append(f"- resized MPP: cell {min(mc):.4f}–{max(mc):.4f}, tissue {min(mt):.4f}–{max(mt):.4f}\n")

    R.append("## Split counts / file formats\n")
    R.append("| split | cell img | tissue img | cell csv | tissue png | metadata |\n|---|---|---|---|---|---|")
    ids = {}
    for s in SPLITS:
        ci = sorted((root / f"images/{s}/cell").glob("*.jpg"))
        ti = sorted((root / f"images/{s}/tissue").glob("*.jpg"))
        ca = sorted((root / f"annotations/{s}/cell").glob("*.csv"))
        ta = sorted((root / f"annotations/{s}/tissue").glob("*.png"))
        nm = sum(v["subset"] == s for v in pairs.values())
        ids[s] = [p.stem for p in ci]
        assert [p.stem for p in ti] == ids[s] == [p.stem for p in ca] == [p.stem for p in ta], s
        assert all(pairs[i]["subset"] == s for i in ids[s])
        R.append(f"| {s} | {len(ci)} | {len(ti)} | {len(ca)} | {len(ta)} | {nm} |")
    R.append("\nFile stems match across images/annotations and metadata `subset` for all splits.\n")

    # image sizes / mask values (all splits: format only)
    sizes, mvals, cvals, coord_max = collections.Counter(), collections.Counter(), collections.Counter(), 0
    for s in SPLITS:
        for i in ids[s]:
            for kind in ("cell", "tissue"):
                im = Image.open(root / f"images/{s}/{kind}/{i}.jpg")
                sizes[(s, kind, im.size, im.mode)] += 1
            m = np.array(Image.open(root / f"annotations/{s}/tissue/{i}.png"))
            sizes[(s, "tissue_mask", m.shape, m.dtype.str)] += 1
            mvals.update({(s, int(u)) for u in np.unique(m)})
            pts = read_csv(root / f"annotations/{s}/cell/{i}.csv")
            if len(pts):
                cvals.update({(s, int(u)) for u in np.unique(pts[:, 2])})
                coord_max = max(coord_max, int(pts[:, :2].max()))
    R.append("### Image sizes / modes\n")
    R += [f"- {k}: {n}" for k, n in sorted(sizes.items())]
    R.append("\n### Unique values\n")
    R.append(f"- tissue mask values present per split (split, value): {sorted(mvals)}")
    R.append(f"- cell CSV class values per split: {sorted(cvals)}")
    R.append(f"- cell CSV format: `x,y,class` (no header), integer px; max coord = {coord_max}\n")

    # statistics: train + val only
    R.append("## Statistics (train / val only)\n")
    for s in ("train", "val"):
        org = collections.Counter(pairs[i]["organ"] for i in ids[s])
        R.append(f"### {s}\n\nOrgans: " + ", ".join(f"{k} {v}" for k, v in org.most_common()) + "\n")
        n_tc, n_bc = [], []
        pix = collections.Counter()
        for i in ids[s]:
            pts = read_csv(root / f"annotations/{s}/cell/{i}.csv")
            n_bc.append(int((pts[:, 2] == 1).sum()) if len(pts) else 0)
            n_tc.append(int((pts[:, 2] == 2).sum()) if len(pts) else 0)
            m = np.array(Image.open(root / f"annotations/{s}/tissue/{i}.png"))
            u, c = np.unique(m, return_counts=True)
            pix.update(dict(zip(u.tolist(), c.tolist())))
        n_tc, n_bc = np.array(n_tc), np.array(n_bc)
        tot = n_tc + n_bc
        R.append("| | total | mean/patch | median | max | patches with 0 |\n|---|---|---|---|---|---|")
        for name, a in (("TC", n_tc), ("BC", n_bc), ("all", tot)):
            R.append(f"| {name} | {a.sum()} | {a.mean():.1f} | {np.median(a):.0f} | {a.max()} | {(a == 0).sum()} |")
        T = sum(pix.values())
        R.append("\nTissue pixel ratio: " + ", ".join(
            f"{ {1: 'BG', 2: 'CA', 255: 'UNK'}.get(k, k)}={v / T * 100:.1f}%" for k, v in sorted(pix.items())) + "\n")

    # alignment figures (train)
    R.append("## Alignment check figures\n")
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(ids["train"], args.n_fig, replace=False).tolist())
    cmap = {1: (0.2, 0.6, 1.0), 2: (1.0, 0.4, 0.0), 255: (0.6, 0.6, 0.6)}
    for i in pick:
        v = pairs[i]
        timg = np.array(Image.open(root / f"images/train/tissue/{i}.jpg"))
        cimg = np.array(Image.open(root / f"images/train/cell/{i}.jpg"))
        tm = np.array(Image.open(root / f"annotations/train/tissue/{i}.png"))
        pts = read_csv(root / f"annotations/train/cell/{i}.csv")
        cx, cy = v["patch_x_offset"] * timg.shape[1], v["patch_y_offset"] * timg.shape[0]
        x0, y0 = int(round(cx - 128)), int(round(cy - 128))
        crop = timg[y0:y0 + 256, x0:x0 + 256]
        crop_up = np.array(Image.fromarray(crop).resize((1024, 1024), Image.BICUBIC))
        mcrop = np.array(Image.fromarray(tm[y0:y0 + 256, x0:x0 + 256]).resize((1024, 1024), Image.NEAREST))

        def overlay(img, m, a=0.35):
            o = img.astype(float) / 255
            for k, col in cmap.items():
                o[m == k] = (1 - a) * o[m == k] + a * np.array(col)
            return o

        fig, ax = plt.subplots(1, 4, figsize=(22, 6))
        ax[0].imshow(overlay(timg, tm))
        ax[0].add_patch(mpatches.Rectangle((x0, y0), 256, 256, fill=False, ec="lime", lw=2))
        ax[0].set_title(f"{i} tissue + mask (blue BG, orange CA, grey UNK) + cell FoV")
        ax[1].imshow(crop_up)
        ax[1].set_title("tissue crop 256 → ×4 upsampled")
        ax[2].imshow(cimg)
        ax[2].set_title(f"cell image ({v['organ']})")
        ax[3].imshow(overlay(cimg, mcrop))
        for cls, col, mk in ((2, "red", "o"), (1, "cyan", "^")):
            p = pts[pts[:, 2] == cls] if len(pts) else pts
            ax[3].scatter(p[:, 0], p[:, 1], s=14, c=col, marker=mk, label={2: "TC", 1: "BC"}[cls])
        ax[3].legend(loc="upper right")
        ax[3].set_title("cell image + tissue mask crop + cell points")
        for a in ax:
            a.axis("off")
        plt.tight_layout()
        fn = figdir / f"align_{i}.jpg"
        plt.savefig(fn, dpi=60)
        plt.close(fig)
        R.append(f"![{i}](figures/{fn.name})")
    (ROOT / "reports" / "data_report.md").write_text("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
