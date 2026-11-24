#!/usr/bin/env python
"""Stream A-1 report: reports/A1_encoder_results.md + reports/figures/A1/*.png from runs/*_scr.

Reads runs/<exp>/{config.yaml, metrics.csv, eval_val/metrics.json, postprocess.json}. Free-text
conclusions live in reports/A1_notes.md and are appended. Val only (test split never touched).
    python3 scripts/make_A1_report.py
"""
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNS, REP = ROOT / "runs", ROOT / "reports"
FIG = REP / "figures" / "A1"
REF = {"tissue": "tissue_r50bt_scr", "cell": "cell_r50bt_scr"}  # aug v1 references


def ref_name(task, aug):
    """Reference run with the SAME aug version (different aug versions are not compared directly)."""
    return f"{task}_r50bt_scr" if aug == "v1" else f"{task}_r50bt_{aug.replace('v', 'aug')}_scr"


def v1_name(exp):
    """aug-v2 run -> the same config trained with aug v1."""
    return exp.replace("_aug2", "")
BLUE, ORANGE, GREY, INK, INK2 = "#2a78d6", "#eb6834", "#9a9a96", "#0b0b0b", "#52514e"


def encoder_name(m):
    if m["backbone"] == "vit_s":
        return f"DINO ViT-S/{m.get('vit_patch', 16)}"
    return {"lunit_r50": f"Lunit R50 {m.get('ssl_key', 'BT')}", "imagenet_r50": "ImageNet R50"}[m["backbone"]]


def load_runs():
    rows = []
    for d in sorted(RUNS.glob("*_scr")):
        mj = d / "eval_val" / "metrics.json"
        if not mj.exists() or not (d / "config.yaml").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        res = json.loads(mj.read_text())
        hist = pd.read_csv(d / "metrics.csv")
        m = cfg["model"]
        r = {"exp": d.name, "task": cfg["task"], "encoder": encoder_name(m),
             "blocks": f"({m['low_block']}, {m['high_block']})" if m["backbone"] == "vit_s" else "-",
             "frozen": bool(m.get("freeze_encoder", False)), "aug": cfg["data"].get("aug_version", "v1"),
             "epochs": int(hist["epoch"].max()) + 1, "best_epoch": res.get("epoch"),
             "time_min": (hist["epoch_time_s"].sum() + hist.get("val_time_s", pd.Series(dtype=float)).sum()) / 60,
             # median per-epoch peak: the max is a one-off cudnn-benchmark spike at the first epoch of each stage
             "peak_gib": hist["peak_mem_gib"].median(), "git": cfg.get("_meta", {}).get("git", "")[:7],
             "res": res}
        rows.append(r)
    return rows


def pct(v):
    return f"{100 * v:.2f}"


def bar_chart(labels, values, path, title, xlabel, ref=None, highlight=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(labels) + 1.2))
    # dot plot (not bars): the axis does not start at 0, so lengths would mislead
    colors = [GREY if highlight and lab == highlight else BLUE for lab in labels]
    y = range(len(labels))
    ax.scatter(values, list(y), s=64, color=colors, zorder=3, edgecolors="white", linewidths=2)
    for i, v in enumerate(values):
        ax.text(v + 0.2, i, f"{v:.2f}", va="center", fontsize=9, color=INK)
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=1, ls="--")
    ax.set_yticks(list(y), labels, fontsize=9, color=INK)
    ax.invert_yaxis()
    lo = min(values) - 3
    ax.set_xlim(lo, max(values) + 2)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e5e4df", lw=0.8)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def grouped_chart(groups, ft, frz, path, title, ylabel, names=("full FT (2-stage)", "frozen encoder")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    # dumbbell: FT and frozen per group on a shared (non-zero) axis
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(groups)), 3.8))
    for xi, a, b in zip(x, ft, frz):
        ax.plot([xi, xi], [a, b], color="#d4d3cd", lw=2, zorder=1)
    for vals, col, name, dx in ((ft, BLUE, names[0], -0.12), (frz, ORANGE, names[1], 0.12)):
        ax.scatter(x, vals, s=64, color=col, label=name, zorder=3, edgecolors="white", linewidths=2)
        for xi, v in zip(x, vals):
            if v == v:
                ax.text(xi + dx, v, f"{v:.1f}", ha="right" if dx < 0 else "left", va="center", fontsize=9, color=INK)
    ax.set_xticks(x, groups, color=INK)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    allv = [v for v in ft + frz if v == v]
    ax.set_ylim(min(allv) - 5, max(allv) + 3)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e4df", lw=0.8)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    runs = sorted(load_runs(), key=lambda r: (r["aug"], r["exp"]))
    by = {r["exp"]: r for r in runs}
    L = ["# A-1 Encoder variants — results (val, 137 pairs)", "",
         "Generated by `scripts/make_A1_report.py`. Test split not used. All runs: seed 0, full baseline schedule "
         "(5 epochs encoder frozen + 95 epochs full FT, bs 8, 512 crop, fp16), Tesla V100 16 GB. "
         "Compare to the re-run reference `*_r50bt_scr`, not to baseline v1 (different GPU/torch build). "
         "Single seed: differences of ~1 point are within seed/val noise (val swings ±3 mIoU between checkpoints in the baseline).",
         "", "Setup details: [A1_step0.md](A1_step0.md).", ""]

    # ---- tissue
    t = [r for r in runs if r["task"] == "tissue"]
    L += ["## Tissue segmentation (mIoU, BG/CA)", "",
          "| run | encoder | (low, high) block | frozen | aug | epochs | best ep | train time (min) | peak mem (GiB) | IoU BG | IoU CA | **mIoU** | Δ vs R50-BT (same aug) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in t:
        s = r["res"]
        ref_t = by.get(ref_name("tissue", r["aug"]), {}).get("res", {}).get("miou")
        d = f"{100 * (s['miou'] - ref_t):+.2f}" if ref_t is not None else "-"
        L.append(f"| {r['exp']} | {r['encoder']} | {r['blocks']} | {'yes' if r['frozen'] else 'no'} | {r['aug']} | {r['epochs']} | "
                 f"{r['best_epoch']} | {r['time_min']:.0f} | {r['peak_gib']:.2f} | {pct(s['iou_bg'])} | {pct(s['iou_ca'])} | "
                 f"**{pct(s['miou'])}** | {d} |")
    # ---- cell
    c = [r for r in runs if r["task"] == "cell"]
    L += ["", "## Cell detection (OCELOT official-equivalent F1, 15 px)", "",
          "| run | encoder | (low, high) block | frozen | aug | epochs | best ep | train time (min) | peak mem (GiB) | post-process (thr, md) | F1 TC | F1 BC | **BC precision** | BC recall | **mF1** | Δ vs R50-BT (same aug) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in c:
        s = r["res"]
        ref_c = by.get(ref_name("cell", r["aug"]), {}).get("res", {}).get("mf1")
        d = f"{100 * (s['mf1'] - ref_c):+.2f}" if ref_c is not None else "-"
        L.append(f"| {r['exp']} | {r['encoder']} | {r['blocks']} | {'yes' if r['frozen'] else 'no'} | {r['aug']} | {r['epochs']} | "
                 f"{r['best_epoch']} | {r['time_min']:.0f} | {r['peak_gib']:.2f} | {s['threshold_abs']}, {s['min_distance']} | "
                 f"{pct(s['f1_tc'])} | {pct(s['f1_bc'])} | **{pct(s['precision_bc'])}** | {pct(s['recall_bc'])} | **{pct(s['mf1'])}** | {d} |")

    # ---- per organ
    for task, key, ref in (("tissue", "miou", REF["tissue"]), ("cell", "mf1", REF["cell"])):
        rs = [r for r in runs if r["task"] == task]
        if not rs:
            continue
        organs = sorted({o for r in rs for o in r["res"].get("by_organ", {})})
        L += ["", f"## Per-organ {task} {'mIoU' if task == 'tissue' else 'mF1'} (Δ vs R50-BT with the same aug, in parentheses)", "",
              "| run | " + " | ".join(organs) + " |", "|---|" + "---|" * len(organs)]
        for r in rs:
            ref = ref_name(task, r["aug"])
            refo = by.get(ref, {}).get("res", {}).get("by_organ", {})
            cells = []
            for o in organs:
                v = r["res"]["by_organ"].get(o, {}).get(key)
                if v is None or v != v:
                    cells.append("-")
                    continue
                rv = refo.get(o, {}).get(key)
                cells.append(f"{100 * v:.1f}" + (f" ({100 * (v - rv):+.1f})" if rv is not None and r["exp"] != ref else ""))
            L.append(f"| {r['exp']} | " + " | ".join(cells) + " |")

    # ---- figures
    figs = []
    for task, key, lab in (("tissue", "miou", "val mIoU (%)"), ("cell", "mf1", "val mF1 (%)")):
        rs = [r for r in runs if r["task"] == task and not r["frozen"] and r["aug"] == "v1"]
        if len(rs) >= 2:
            names = [r["exp"].removeprefix(f"{task}_").removesuffix("_scr") for r in rs]
            p = FIG / f"{task}_encoders.png"
            bar_chart(names, [100 * r["res"][key] for r in rs], p, f"{task}: encoder / ViT block combo (full FT)", lab,
                      ref=100 * by[REF[task]]["res"][key] if REF[task] in by else None, highlight="r50bt")
            figs.append(p)
    groups, ft, frz = [], [], []
    for task, key in (("tissue", "miou"), ("cell", "mf1")):
        for fz in [r for r in runs if r["task"] == task and r["frozen"] and r["aug"] == "v1"]:
            base = fz["exp"].replace("_frz", "")
            if base in by:
                groups.append(f"{task}\n{base.removeprefix(task + '_').removesuffix('_scr')}")
                ft.append(100 * by[base]["res"][key])
                frz.append(100 * fz["res"][key])
    if groups:
        p = FIG / "freeze_vs_ft.png"
        grouped_chart(groups, ft, frz, p, "Frozen encoder vs full fine-tuning (aug v1)", "val mIoU / mF1 (%)")
        figs.append(p)
    # aug v1 -> v2 (same config otherwise)
    pairs = [(by[v1_name(r["exp"])], r) for r in runs if r["aug"] == "v2" and v1_name(r["exp"]) in by]
    if pairs:
        L += ["", "## aug v1 → v2 (same config; v2 = v1 + HED stain jitter + random scale 0.8–1.25)", "",
              "| config | task | v1 | v2 | Δ | v1 BC precision | v2 BC precision | v1 best ep | v2 best ep |",
              "|---|---|---|---|---|---|---|---|---|"]
        g2, a1, a2 = [], [], []
        for a, b in pairs:
            key = "miou" if a["task"] == "tissue" else "mf1"
            bp = (pct(a["res"]["precision_bc"]), pct(b["res"]["precision_bc"])) if key == "mf1" else ("-", "-")
            L.append(f"| {a['exp'].removeprefix(a['task'] + '_').removesuffix('_scr')} | {a['task']} | {pct(a['res'][key])} | "
                     f"{pct(b['res'][key])} | **{100 * (b['res'][key] - a['res'][key]):+.2f}** | {bp[0]} | {bp[1]} | "
                     f"{a['best_epoch']} | {b['best_epoch']} |")
            g2.append(f"{a['task']}\n{a['exp'].removeprefix(a['task'] + '_').removesuffix('_scr')}")
            a1.append(100 * a["res"][key])
            a2.append(100 * b["res"][key])
        # one chart per task (mIoU and mF1 are different metrics)
        for task in ("tissue", "cell"):
            idx = [i for i, g in enumerate(g2) if g.startswith(task)]
            if idx:
                p = FIG / f"aug_v1_vs_v2_{task}.png"
                grouped_chart([g2[i].split("\n")[1] for i in idx], [a1[i] for i in idx], [a2[i] for i in idx], p,
                              f"{task}: aug v1 vs v2", "val mIoU (%)" if task == "tissue" else "val mF1 (%)",
                              names=("aug v1", "aug v2"))
                figs.append(p)
    if figs:
        L += ["", "## Figures", ""] + [f"![{p.stem}](figures/A1/{p.name})" for p in figs]
        L.append("")
        L.append("Grey bar / dashed line = R50-BT reference (`*_r50bt_scr`).")

    # ---- artefacts
    L += ["", "## Artefacts", "", "| run | config | checkpoint | val predictions (fp16 npz) |", "|---|---|---|---|"]
    for r in runs:
        L.append(f"| {r['exp']} | `configs/A1/{'aug2/' if r['aug'] == 'v2' else ''}{r['exp']}.yaml` | `runs/{r['exp']}/best.pt` | `runs/{r['exp']}/preds_val/` |")

    notes = REP / "A1_notes.md"
    if notes.exists():
        L += ["", notes.read_text().strip()]
    (REP / "A1_encoder_results.md").write_text("\n".join(L) + "\n")
    print(f"wrote {REP / 'A1_encoder_results.md'} ({len(runs)} runs, {len(figs)} figures)")


if __name__ == "__main__":
    main()
