"""A-2 ctx: cell errors by distance to the CA boundary (val), to test where tissue context helps.

For each run: infer val with its best.pt and tuned postprocess.json, match to GT with the metric's per-class rule,
then bin every GT cell and every prediction by the signed distance to the GT CA boundary at its location
(data/ctx/gt/val channel 1; + inside CA). Per band:
  TC/BC recall, TC/BC precision, TC→BC and BC→TC confusion (GT cell unmatched in its class but an unmatched
  prediction of the other class within 15 px).

  PYTHONPATH=src python3 scripts/a2ctx_errors.py cell_r50bt_frz_aug2_scr cell_r50bt_frz_aug2_ctxall_s0 ...
  -> reports/A2ctx_errors_by_distance.csv (+ printed table)
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from ocelot.data.labels import CELL_BC, CELL_TC
from ocelot.engine.evaluate import infer, make_loader, match_labels
from ocelot.models.build import build_model
from ocelot.postprocess import cell_probs_to_points
from ocelot.utils import load_config, resolve

BANDS = [(-np.inf, -50), (-50, 0), (0, 50), (50, np.inf)]          # µm; + inside CA
BAND_NAMES = ["outside >50µm", "outside 0-50µm", "inside 0-50µm", "inside >50µm"]
CUTOFF = 15


def band_of(sd_um):
    return np.digitize(sd_um, [-50, 0, 50])   # 0..3 as BANDS


def sdist_at(gt_ctx_dir, sid, pts):
    sd = np.load(gt_ctx_dir / f"{sid}.npy")[1].astype(np.float32) * 100.0   # µm, [256, 256] = cell px / 4
    if len(pts) == 0:
        return np.zeros(0)
    return sd[np.clip(pts[:, 1] // 4, 0, 255), np.clip(pts[:, 0] // 4, 0, 255)]


def run_errors(exp):
    run = resolve("runs") / exp
    cfg = load_config(run / "config.yaml")
    pp = json.loads((run / "postprocess.json").read_text())
    model = build_model(cfg, pretrained=False).cuda()
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["model"])
    gt_dir = resolve("data/ctx/gt/val")
    acc = {k: np.zeros(4) for k in ("gt_tc", "gt_bc", "tp_gt_tc", "tp_gt_bc", "pr_tc", "pr_bc", "tp_pr_tc",
                                    "tp_pr_bc", "tc2bc", "bc2tc")}
    for meta, probs, gt in infer(model, make_loader(cfg, "val"), "cell", cfg["train"].get("amp", "fp16")):
        pred = cell_probs_to_points(probs, pp["min_distance"], pp["threshold_abs"])   # [x, y, cls, conf]
        gt = np.asarray(gt).reshape(-1, 3)
        pl, gl = match_labels(pred, gt, CUTOFF)
        gb = band_of(sdist_at(gt_dir, meta["id"], gt))
        pb = band_of(sdist_at(gt_dir, meta["id"], pred[:, :2].astype(int)))
        for c, n in ((CELL_TC, "tc"), (CELL_BC, "bc")):
            np.add.at(acc[f"gt_{n}"], gb[gt[:, 2] == c], 1)
            np.add.at(acc[f"tp_gt_{n}"], gb[(gt[:, 2] == c) & gl], 1)
            np.add.at(acc[f"pr_{n}"], pb[pred[:, 2] == c], 1)
            np.add.at(acc[f"tp_pr_{n}"], pb[(pred[:, 2] == c) & pl], 1)
        # confusion: unmatched GT of class c with an unmatched prediction of the other class within the cutoff
        for c, o, key in ((CELL_TC, CELL_BC, "tc2bc"), (CELL_BC, CELL_TC, "bc2tc")):
            g = gt[(gt[:, 2] == c) & ~gl]
            p = pred[(pred[:, 2] == o) & ~pl]
            if len(g) and len(p):
                d = np.linalg.norm(g[:, None, :2].astype(np.float32) - p[None, :, :2].astype(np.float32), axis=2)
                hit = (d <= CUTOFF).any(1)
                np.add.at(acc[key], gb[(gt[:, 2] == c) & ~gl][hit], 1)
    rows = []
    for b, name in enumerate(BAND_NAMES):
        a = {k: v[b] for k, v in acc.items()}
        r = {"exp": exp, "band": name, "n_gt_tc": int(a["gt_tc"]), "n_gt_bc": int(a["gt_bc"])}
        for n in ("tc", "bc"):
            rec = a[f"tp_gt_{n}"] / max(a[f"gt_{n}"], 1)
            prec = a[f"tp_pr_{n}"] / max(a[f"pr_{n}"], 1)
            r[f"recall_{n}"], r[f"precision_{n}"] = rec, prec
            r[f"f1_{n}"] = 2 * rec * prec / max(rec + prec, 1e-7)
        r["tc_to_bc"] = a["tc2bc"] / max(a["gt_tc"], 1)
        r["bc_to_tc"] = a["bc2tc"] / max(a["gt_bc"], 1)
        rows.append(r)
    del model
    torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--out", default="reports/A2ctx_errors_by_distance.csv")
    args = ap.parse_args()
    df = pd.DataFrame([r for e in args.exps for r in run_errors(e)])
    df.to_csv(resolve(args.out), index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df[["exp", "band", "n_gt_tc", "n_gt_bc", "f1_tc", "f1_bc", "precision_bc", "tc_to_bc", "bc_to_tc"]]
              .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
