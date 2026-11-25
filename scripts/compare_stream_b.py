#!/usr/bin/env python
"""Stream B: compare augmentation / stain variants with baseline v1 and apply the "즉시 공유" rule.

Reads runs/<exp>/eval_val/metrics.json (written by ocelot.engine.evaluate) for
    cell_r50bt_s0 / tissue_r50bt_s0                     (baseline v1)
    cell_r50bt_<variant>_s0 / tissue_r50bt_<variant>_s0 (each Stream B variant)
and writes reports/stream_b_results.md:
  * main table: mF1, F1_TC, F1_BC, P_BC, tissue mIoU, delta vs baseline
  * per-organ mF1 / mIoU, spread across organs (std, worst organ) — B-2 looks at the spread, not only the mean
  * share verdict: SHARE if val mF1 >= baseline AND tissue mIoU >= baseline (team rule, 0장)
Missing runs are shown as "-" and never get a SHARE verdict.

Usage: python scripts/compare_stream_b.py [--variants cj0 cjstrong hed randstainna macA macB] [--seed 0]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VARIANTS = ["cj0", "cjstrong", "hed", "hedstrong", "randstainna", "macA", "macB"]


def load(run_dir, exp):
    p = Path(run_dir) / exp / "eval_val" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def organ_scores(m, key):
    return {o: v[key] for o, v in (m or {}).get("by_organ", {}).items()} if m else {}


def f(v, d=2, sign=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v * 100:+.{d}f}" if sign else f"{v * 100:.{d}f}"


def spread(scores):
    v = np.array(list(scores.values()), float)
    return (float(v.std()), float(v.min())) if len(v) else (math.nan, math.nan)


def verdict(cell, tissue, base_cell, base_tissue):
    if not (cell and tissue and base_cell and base_tissue):
        return "incomplete"
    ok = cell["mf1"] >= base_cell["mf1"] and tissue["miou"] >= base_tissue["miou"]
    return "**SHARE**" if ok else "no"


def build(run_dir, variants, seed, baseline_tag=""):
    tag = f"_{baseline_tag}" if baseline_tag else ""
    bc, bt = load(run_dir, f"cell_r50bt{tag}_s{seed}"), load(run_dir, f"tissue_r50bt{tag}_s{seed}")
    rows = [("baseline v1", bc, bt)] + [(v, load(run_dir, f"cell_r50bt_{v}_s{seed}"),
                                         load(run_dir, f"tissue_r50bt_{v}_s{seed}")) for v in variants]
    L = [f"# Stream B results (val, seed {seed}, baseline = cell_r50bt{tag}_s{seed} / tissue_r50bt{tag}_s{seed})", "",
         "Rule: SHARE immediately when val mF1 >= baseline v1 AND tissue mIoU >= baseline v1.", "",
         "| variant | mF1 | Δ | F1_TC | F1_BC | P_BC | mIoU | Δ | organ std (cell / tissue) | worst organ (cell / tissue) | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, c, t in rows:
        cs, ts = spread(organ_scores(c, "mf1")), spread(organ_scores(t, "miou"))
        dc = c["mf1"] - bc["mf1"] if c and bc else None
        dt = t["miou"] - bt["miou"] if t and bt else None
        L.append(f"| {name} | {f(c and c['mf1'])} | {f(dc, sign=True) if name != 'baseline v1' else ''} "
                 f"| {f(c and c['f1_tc'])} | {f(c and c['f1_bc'])} | {f(c and c['precision_bc'])} "
                 f"| {f(t and t['miou'])} | {f(dt, sign=True) if name != 'baseline v1' else ''} "
                 f"| {f(cs[0])} / {f(ts[0])} | {f(cs[1])} / {f(ts[1])} "
                 f"| {'' if name == 'baseline v1' else verdict(c, t, bc, bt)} |")
    for key, label, idx in (("mf1", "cell mF1", 1), ("miou", "tissue mIoU", 2)):
        organs = sorted({o for r in rows for o in organ_scores(r[idx], key)})
        if not organs:
            continue
        base = organ_scores(rows[0][idx], key)
        L += ["", f"## Per organ — {label} (Δ vs baseline in parentheses)", "",
              "| variant | " + " | ".join(organs) + " |", "|---|" + "---|" * len(organs)]
        for name, *ms in rows:
            sc = organ_scores(ms[idx - 1], key)
            cells = []
            for o in organs:
                v = sc.get(o)
                d = "" if name == "baseline v1" or v is None or o not in base else f" ({f(v - base[o], 1, True)})"
                cells.append(f"{f(v, 1)}{d}")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baseline-tag", default="", help='e.g. "screen" -> cell_r50bt_screen_s0 as baseline')
    ap.add_argument("--out", default=str(ROOT / "reports/stream_b_results.md"))
    args = ap.parse_args()
    md = build(args.runs, args.variants, args.seed, args.baseline_tag)
    Path(args.out).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
