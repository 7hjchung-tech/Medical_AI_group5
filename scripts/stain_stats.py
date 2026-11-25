#!/usr/bin/env python
"""Stream B-1: per-organ H&E colour statistics (do organs really differ in staining?).

For every image (cell and tissue FoV) of the given splits:
  * HED: mean / std of the H and E concentrations over tissue pixels (optical density >= 0.15, i.e. not white)
  * LAB: mean / std of L, a, b over all pixels (the statistics RandStainNA re-targets)
Outputs
  reports/stain_stats.csv                     one row per (split, kind, image)
  reports/stain_stats.md                      per-organ table + eta^2 (share of variance explained by organ)
                                              + Macenko reference candidates
  reports/figures/stain_hed_by_organ.png      boxplots of H / E mean per organ
  configs/stain/randstainna_train.yaml        RandStainNA statistics, computed from TRAIN images only
The test split is never read.

Usage: python scripts/stain_stats.py [--splits train val] [--workers 6]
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
from ocelot.data.stain import lab_stats, rgb_to_hed  # noqa: E402

OD_TISSUE = 0.15
COLS = ["H_mean", "H_std", "E_mean", "E_std", "L_mean", "a_mean", "b_mean", "L_std", "a_std", "b_std",
        "tissue_frac"]


def image_stats(path):
    img = np.asarray(Image.open(path).convert("RGB"))
    od = -np.log((img.astype(np.float64) + 1) / 256.0)
    tissue = (od >= OD_TISSUE).all(-1)
    hed = rgb_to_hed(img)
    sel = hed[tissue] if tissue.sum() >= 100 else hed.reshape(-1, 3)
    lab_m, lab_s = lab_stats(img)
    return [sel[:, 0].mean(), sel[:, 0].std(), sel[:, 1].mean(), sel[:, 1].std(), *lab_m, *lab_s, tissue.mean()]


def _job(a):
    split, kind, i, path = a
    return (split, kind, i, *image_stats(path))


def eta_squared(values, groups):
    """Between-group sum of squares / total sum of squares (one-way ANOVA effect size)."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    grand = values.mean()
    ss_tot = ((values - grand) ** 2).sum()
    ss_b = sum((groups == g).sum() * (values[groups == g].mean() - grand) ** 2 for g in np.unique(groups))
    return ss_b / ss_tot if ss_tot > 0 else float("nan")


def randstainna_stats(df):
    out = {}
    for kind, d in df.groupby("kind"):
        m, s = d[["L_mean", "a_mean", "b_mean"]].to_numpy(), d[["L_std", "a_std", "b_std"]].to_numpy()
        out[kind] = {"mean_mean": m.mean(0).round(4).tolist(), "mean_std": m.std(0).round(4).tolist(),
                     "std_mean": s.mean(0).round(4).tolist(), "std_std": s.std(0).round(4).tolist(),
                     "n_images": int(len(d))}
    return out


def reference_candidates(df, n=2):
    """Train sample ids whose CELL image is closest (z-scored H/E statistics) to the median, from n different
    organs, with > 50 % tissue. The id is used as a Macenko reference PAIR (its cell image for cell FoVs,
    its tissue image for tissue FoVs); B-3 compares two such references."""
    d = df[(df.split == "train") & (df.kind == "cell") & (df.tissue_frac > 0.5)].copy()
    feats = ["H_mean", "E_mean", "H_std", "E_std"]
    z = (d[feats] - d[feats].median()) / d[feats].std()
    d["dist"] = np.sqrt((z ** 2).sum(axis=1))
    picks = []
    for _, r in d.sort_values("dist").iterrows():
        if r.organ not in {p.organ for p in picks}:
            picks.append(r)
        if len(picks) == n:
            break
    return picks


def to_markdown(df, eta, refs):
    L = ["# Stream B-1 — per-organ H&E colour statistics", "",
         "HED = Ruifrok–Johnston colour deconvolution (skimage matrix), mean over tissue pixels (OD ≥ 0.15). "
         "LAB over all pixels. Splits: " + ", ".join(sorted(df.split.unique())) + " (test not read).", ""]
    for kind in ("cell", "tissue"):
        d = df[df.kind == kind]
        L += [f"## {kind} FoV", "",
              "| organ | n | H mean | H std | E mean | E std | L mean | a mean | b mean | tissue frac |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for organ, g in d.groupby("organ"):
            L.append(f"| {organ} | {len(g)} | {g.H_mean.mean():.4f} ± {g.H_mean.std():.4f} | {g.H_std.mean():.4f} "
                     f"| {g.E_mean.mean():.4f} ± {g.E_mean.std():.4f} | {g.E_std.mean():.4f} "
                     f"| {g.L_mean.mean():.1f} | {g.a_mean.mean():.1f} | {g.b_mean.mean():.1f} "
                     f"| {g.tissue_frac.mean():.2f} |")
        L += ["", "η² (share of between-image variance explained by organ; 0 = organs identical, 1 = organ explains all):",
              "", "| stat | " + " | ".join(eta[kind]) + " |", "|---|" + "---|" * len(eta[kind]),
              "| η² | " + " | ".join(f"{v:.2f}" for v in eta[kind].values()) + " |", ""]
    L += ["## Macenko reference candidates (train sample ids; cell FoV closest to the median H/E statistics)", "",
          "| id | organ | H mean | E mean | tissue frac |", "|---|---|---|---|---|"]
    L += [f"| {r.id} | {r.organ} | {r.H_mean:.4f} | {r.E_mean:.4f} | {r.tissue_frac:.2f} |" for r in refs]
    L += ["", "Rule of thumb: η² < 0.06 small, 0.06–0.14 medium, > 0.14 large organ effect.", ""]
    return "\n".join(L)


def plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for r, kind in enumerate(("cell", "tissue")):
        d = df[df.kind == kind]
        organs = sorted(d.organ.unique())
        for c, stat in enumerate(("H_mean", "E_mean")):
            ax = axes[r, c]
            ax.boxplot([d[d.organ == o][stat] for o in organs])   # no labels= kwarg: renamed in matplotlib 3.9
            ax.set_xticks(range(1, len(organs) + 1), organs)
            ax.set_title(f"{kind} FoV — {stat}")
            ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    import pandas as pd
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data/ocelot2023_v1.0.1/ocelot2023_v1.0.1"))
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--stats-out", default=str(ROOT / "configs/stain/randstainna_train.yaml"))
    args = ap.parse_args()
    if "test" in args.splits:
        raise SystemExit("test split is locked (CLAUDE.md)")
    root, out = Path(args.root), Path(args.out)
    meta = json.loads((root / "metadata.json").read_text())["sample_pairs"]
    jobs = [(s, k, p.stem, p) for s in args.splits for k in ("cell", "tissue")
            for p in sorted((root / f"images/{s}/{k}").glob("*.jpg"))]
    print(f"{len(jobs)} images")
    if args.workers > 1:
        with Pool(args.workers) as pool:
            rows = pool.map(_job, jobs, chunksize=8)
    else:
        rows = [_job(j) for j in jobs]
    df = pd.DataFrame(rows, columns=["split", "kind", "id", *COLS])
    df.insert(3, "organ", [meta[i]["organ"] for i in df.id])
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    df.to_csv(out / "stain_stats.csv", index=False)

    eta = {k: {s: eta_squared(d[s], d.organ) for s in ("H_mean", "E_mean", "H_std", "E_std", "L_mean", "a_mean",
                                                       "b_mean")} for k, d in df.groupby("kind")}
    refs = reference_candidates(df)
    (out / "stain_stats.md").write_text(to_markdown(df, eta, refs))
    plot(df, out / "figures/stain_hed_by_organ.png")

    stats = randstainna_stats(df[df.split == "train"])
    Path(args.stats_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats_out).write_text("# RandStainNA LAB statistics from TRAIN images (scripts/stain_stats.py)\n"
                                    + yaml.safe_dump(stats, sort_keys=False))
    print(f"-> {out / 'stain_stats.md'}, {out / 'stain_stats.csv'}, {args.stats_out}")
    print("Macenko reference candidates:", [(r.id, r.organ) for r in refs])


if __name__ == "__main__":
    main()
