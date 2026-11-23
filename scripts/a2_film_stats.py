#!/usr/bin/env python
"""How far the learned FiLM values moved from zero, per FiLM run (reads runs/<exp>/best.pt).

    PYTHONPATH=src python scripts/a2_film_stats.py [--runs runs]

Columns (FiLM: F' = F * (1 + eps*tanh(g + delta_g[organ])) + eps*(b + delta_b[organ])):
  shared_scale_max  max over channels of |eps*tanh(g)|                 (organ-independent part of the scale)
  organ_extra_max   max over organs, channels of |eps*tanh(g+dg) - eps*tanh(g)|   (what knowing the organ adds)
  shift_max         max |eps*(b + delta_b)|
  delta_mean        mean |delta_g|
A value of the order lr * sqrt(steps) (~0.005 at lr 1e-4, 5000 steps) is what noise alone produces with Adam.
"""
import argparse
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    runs = Path(ap.parse_args().runs)
    print(f"{'exp':28s} {'best_ep':>7s} {'eps':>5s} {'lr_mult':>7s} {'shared_scale_max':>16s} "
          f"{'organ_extra_max':>15s} {'shift_max':>9s} {'delta_mean':>10s}")
    for p in sorted(runs.glob("cell_r50bt*/best.pt")):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"]
        if "organ_film.g" not in sd:
            continue
        fc = (ck.get("cfg") or {}).get("model", {}).get("organ_film", {}) or {}
        eps, mult = float(fc.get("eps", 0.1)), float(fc.get("lr_mult", 1.0))
        g, b, dg, db = (sd[f"organ_film.{k}"].float() for k in ("g", "b", "delta_g", "delta_b"))
        shared = eps * torch.tanh(g)
        organ = eps * torch.tanh(g + dg) - shared
        print(f"{p.parent.name:28s} {ck.get('epoch', -1):7d} {eps:5.2f} {mult:7.0f} {shared.abs().max():16.4f} "
              f"{organ.abs().max():15.4f} {(eps * (b + db)).abs().max():9.4f} {dg.abs().mean():10.5f}")


if __name__ == "__main__":
    main()
