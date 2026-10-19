#!/usr/bin/env python
"""Step 9: collect runs/<exp>/{metrics.csv, eval_val/metrics.json, eval_val/sweep.csv} into
reports/baseline_results.md + reports/figures/learning_curves.png.
Free-text discussion is taken from reports/baseline_notes.md (if present) and appended.

Usage: python scripts/make_report.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
REP = ROOT / "reports"
EXPS = {"tissue": ["tissue_r50bt_s0", "tissue_r50in_s0"], "cell": ["cell_r50bt_s0", "cell_r50in_s0"]}
ENC = {"r50bt": "Lunit R50 BT", "r50in": "ImageNet R50"}
COLORS = {"r50bt": "#2a78d6", "r50in": "#eb6834"}  # dataviz default categorical slots 1, 2
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(exp):
    d = RUNS / exp
    m = json.loads((d / "eval_val/metrics.json").read_text()) if (d / "eval_val/metrics.json").exists() else None
    h = pd.read_csv(d / "metrics.csv") if (d / "metrics.csv").exists() else None
    return m, h


def pct(v):
    return f"{100 * v:.2f}"


def main():
    L = ["# Baseline results (val, 137 pairs)\n",
         "Test split was not used. Model selection (best epoch) and the cell post-process were chosen on val, so "
         "these val numbers are optimistic estimates of held-out performance.\n"]
    # tissue
    L.append("## Task B — Tissue segmentation (mIoU over BG/CA, UNK ignored)\n")
    L.append("| exp | encoder | best epoch | IoU BG | IoU CA | **mIoU** | mIoU (per-image mean) |\n|---|---|---|---|---|---|---|")
    res = {}
    for e in EXPS["tissue"]:
        m, _ = load(e)
        res[e] = m
        if m:
            L.append(f"| {e} | {ENC[e.split('_')[1]]} | {m['epoch']} | {pct(m['iou_bg'])} | {pct(m['iou_ca'])} | "
                     f"**{pct(m['miou'])}** | {pct(m['miou_per_image'])} |")
        else:
            L.append(f"| {e} | {ENC[e.split('_')[1]]} | — | not finished | | | |")
    L.append("\n## Task A — Cell detection (OCELOT official-equivalent F1, 15 px)\n")
    L.append("| exp | encoder | best epoch | post-process (thr, min_dist) | F1 TC | F1 BC | **mF1** | P TC | R TC | P BC | R BC |\n"
             "|---|---|---|---|---|---|---|---|---|---|---|")
    for e in EXPS["cell"]:
        m, _ = load(e)
        res[e] = m
        if m:
            L.append(f"| {e} | {ENC[e.split('_')[1]]} | {m['epoch']} | {m['threshold_abs']}, {m['min_distance']} | "
                     f"{pct(m['f1_tc'])} | {pct(m['f1_bc'])} | **{pct(m['mf1'])}** | {pct(m['precision_tc'])} | "
                     f"{pct(m['recall_tc'])} | {pct(m['precision_bc'])} | {pct(m['recall_bc'])} |")
        else:
            L.append(f"| {e} | {ENC[e.split('_')[1]]} | — | not finished | | | | | | | |")
    L.append("\nReference: OCELOT paper (arXiv 2303.13110) Cell-only baseline, DeepLabV3+ **ResNet-34**: "
             "val 68.9 / test 64.4 mF1.\n")

    # SSL vs ImageNet
    t_bt, t_in, c_bt, c_in = (res.get(k) for k in ("tissue_r50bt_s0", "tissue_r50in_s0", "cell_r50bt_s0", "cell_r50in_s0"))
    L.append("## SSL (BT) vs ImageNet\n")
    L.append("| task | metric | Lunit BT | ImageNet | Δ (BT − IN) |\n|---|---|---|---|---|")
    if t_bt and t_in:
        L.append(f"| tissue | mIoU | {pct(t_bt['miou'])} | {pct(t_in['miou'])} | {100 * (t_bt['miou'] - t_in['miou']):+.2f} |")
    if c_bt and c_in:
        L.append(f"| cell | mF1 | {pct(c_bt['mf1'])} | {pct(c_in['mf1'])} | {100 * (c_bt['mf1'] - c_in['mf1']):+.2f} |")
    L.append("\nSingle seed (s0) each: differences of ~1 point are within typical seed variance and should not be "
             "over-interpreted.\n")

    # per organ
    L.append("## Per-organ val metrics\n")
    organs = sorted({o for m in res.values() if m for o in m.get("by_organ", {})})
    if organs:
        L.append("| organ | " + " | ".join(e for e in EXPS["tissue"] + EXPS["cell"]) + " |\n|---|" + "---|" * 4)
        for o in organs:
            cells = []
            for e in EXPS["tissue"] + EXPS["cell"]:
                m = res.get(e)
                key = "miou" if e.startswith("tissue") else "mf1"
                cells.append(pct(m["by_organ"][o][key]) if m and o in m.get("by_organ", {}) else "—")
            L.append(f"| {o} | " + " | ".join(cells) + " |")
        L.append("\n(tissue columns: mIoU; cell columns: mF1)\n")

    # sweep tables
    for e in EXPS["cell"]:
        p = RUNS / e / "eval_val/sweep.csv"
        if p.exists():
            s = pd.read_csv(p).pivot(index="threshold_abs", columns="min_distance", values="mf1")
            L.append(f"### Post-process sweep (val mF1) — {e}\n")
            L.append("| threshold_abs \\ min_distance | " + " | ".join(str(c) for c in s.columns) + " |\n|---|" + "---|" * len(s.columns))
            for t, row in s.iterrows():
                L.append(f"| {t} | " + " | ".join(pct(v) for v in row) + " |")
            L.append("")

    # learning curves: small multiples, one per task (one y-scale each), 2 series per panel
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    for col, (task, key, label) in enumerate((("tissue", "val_miou", "val mIoU"), ("cell", "val_mf1", "val mF1"))):
        for e in EXPS[task]:
            _, h = load(e)
            if h is None:
                continue
            enc = e.split("_")[1]
            c = COLORS[enc]
            axes[0, col].plot(h["epoch"], h["train_loss"], color=c, lw=2, label=ENC[enc])
            v = h.dropna(subset=[key]) if key in h else None
            if v is not None and len(v):
                axes[1, col].plot(v["epoch"], v[key], color=c, lw=2, marker="o", ms=4, label=ENC[enc])
                best = v.loc[v[key].idxmax()]
                axes[1, col].annotate(f"{best[key]:.3f}", (best["epoch"], best[key]), textcoords="offset points",
                                      xytext=(0, 8), ha="center", fontsize=9, color=INK)
        axes[0, col].set_title(f"{task}: train loss", color=INK, loc="left")
        axes[1, col].set_title(f"{task}: {label}", color=INK, loc="left")
        axes[1, col].set_xlabel("epoch (stage 1 = first 5, encoder frozen)", color=MUTED)
    for a in axes.ravel():
        a.grid(True, color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(MUTED)
        a.tick_params(colors=MUTED)
        a.axvspan(-0.5, 4.5, color="#f0efec", zorder=0)
        if a.get_legend_handles_labels()[0]:
            a.legend(frameon=False, labelcolor=INK)
    plt.tight_layout()
    (REP / "figures").mkdir(parents=True, exist_ok=True)
    plt.savefig(REP / "figures/learning_curves.png", dpi=110, facecolor="#fcfcfb")
    plt.close(fig)
    L.append("## Learning curves\n\n![learning curves](figures/learning_curves.png)\n")

    L.append("## Qualitative results (3 best / 3 worst val images by per-image score)\n")
    for e in EXPS["tissue"] + EXPS["cell"]:
        figs = sorted((REP / "figures").glob(f"{e}_*.jpg"), key=lambda p: (("worst" in p.name), p.name))
        if figs:
            L.append(f"**{e}**: " + " · ".join(f"[{p.stem.replace(e + '_', '')}](figures/{p.name})" for p in figs) + "\n")

    notes = REP / "baseline_notes.md"
    if notes.exists():
        L.append(notes.read_text())
    (REP / "baseline_results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
