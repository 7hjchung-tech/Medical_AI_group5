#!/usr/bin/env python
"""A-2 results table from runs/cell_r50bt*/eval_val*/metrics.json (markdown, values in %).

    PYTHONPATH=src python scripts/a2_summary.py [--runs runs]

Per run: post-process, mF1, F1 TC/BC, BC precision, worst per-organ delta vs the baseline of the SAME seed
(cell_r50bt_s<seed>), and mF1 with every organ set to unknown (FiLM runs trained with organ dropout).
Then a seed-averaged table for settings that have more than one seed.
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def split_seed(exp):
    name, _, seed = exp.rpartition("_s")
    return name, seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    runs = Path(ap.parse_args().runs)
    res = {}
    for p in sorted(runs.glob("cell_r50bt*/eval_val/metrics.json")):
        m = load(p)
        res[m["exp"]] = (m, load(p.parent.parent / "eval_val_unknown" / "metrics.json"))
    if not res:
        print("no finished runs under", runs)
        return

    def organ_delta(m, base):
        if not base or "by_organ" not in m or "by_organ" not in base:
            return None
        d = {o: m["by_organ"][o]["mf1"] - base["by_organ"][o]["mf1"] for o in m["by_organ"] if o in base["by_organ"]}
        o = min(d, key=d.get)
        return d[o], o

    pct = lambda v: "" if v is None else f"{100 * v:.2f}"  # noqa: E731
    print("| exp | post (thr, md) | mF1 | F1 TC | F1 BC | BC P | worst organ Δ vs B0 | mF1 unknown |")
    print("|---|---|---|---|---|---|---|---|")
    for exp, (m, unk) in res.items():
        name, seed = split_seed(exp)
        base = res.get(f"cell_r50bt_s{seed}", (None, None))[0] if name != "cell_r50bt" else None
        od = organ_delta(m, base)
        worst = "" if od is None else f"{100 * od[0]:+.2f} ({od[1]})"
        print(f"| {exp} | {m.get('threshold_abs')}, {m.get('min_distance')} | {pct(m['mf1'])} | {pct(m['f1_tc'])} | "
              f"{pct(m['f1_bc'])} | {pct(m.get('precision_bc'))} | {worst} | {pct(unk['mf1']) if unk else ''} |")

    groups = defaultdict(dict)
    for exp, (m, _) in res.items():
        name, seed = split_seed(exp)
        groups[name][seed] = m
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    if not multi:
        return
    base = groups.get("cell_r50bt", {})
    print("\n| setting | seeds | mF1 mean ± sd | worst organ Δ vs B0 (seed-matched means) |")
    print("|---|---|---|---|")
    for name, by_seed in multi.items():
        vals = [m["mf1"] for m in by_seed.values()]
        sd = st.stdev(vals) if len(vals) > 1 else 0.0
        worst = ""
        common = [s for s in by_seed if s in base]
        if name != "cell_r50bt" and common:
            organs = by_seed[common[0]].get("by_organ", {})
            d = {o: st.mean(by_seed[s]["by_organ"][o]["mf1"] - base[s]["by_organ"][o]["mf1"] for s in common)
                 for o in organs}
            o = min(d, key=d.get)
            worst = f"{100 * d[o]:+.2f} ({o}, seeds {','.join(sorted(common))})"
        print(f"| {name} | {','.join(sorted(by_seed))} | {100 * st.mean(vals):.2f} ± {100 * sd:.2f} | {worst} |")


if __name__ == "__main__":
    main()
