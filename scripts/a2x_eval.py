#!/usr/bin/env python
"""A-2 x ctx (no training): learning-free checks on the a-2-ctx models (base = cell_r50bt_frz_{scr,s1,s2},
ctx = cell_r50bt_frz_ctxallorgdec_s{0,1,2}; val only, test never used).

1. TTA / seed ensemble / post-process
   TTA       mean softmax over the 8 flips / 90-degree rotations; the context maps get the same transform
   ensemble  mean softmax of the 3 seeds
   run pp    each run's own postprocess.json (= the queue's sweep, md <= 9); no selection on val -> clean effect
   cross pp  (threshold_abs, min_distance) chosen on one half of val (split by slide) and scored on the other half,
             both ways (md up to 17)
2. Criterion 2 (no organ drops by more than 1 point): per-organ mF1 per seed with each run's pp
3. Tumour cells outside the cancer area (CA): recall of GT TC by distance to the GT CA boundary and of
   tumour-budding candidates (GT TC outside CA in clusters of <= 4 cells, cells linked within 15 um; ITBCC 2016)

    PYTHONPATH=src python3 scripts/a2x_eval.py            (started automatically by scripts/a2x_pipeline.sh)
Writes runs/a2x_eval.json (all numbers) and prints markdown tables.
"""
import argparse
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi
from skimage.feature import peak_local_max

from ocelot.data import labels as L
from ocelot.engine.evaluate import AMP_DTYPES, make_loader
from ocelot.metrics.cell_f1 import DISTANCE_CUTOFF, match_one_class
from ocelot.models.build import build_model
from ocelot.models.ctx_film import model_kwargs
from ocelot.utils import load_config, resolve

TC, BC = L.CELL_TC, L.CELL_BC
TRANSFORMS = [(k, f) for f in (False, True) for k in range(4)]
REGIONS = ["CA 안", "CA 밖 0-20um", "CA 밖 20-50um", "CA 밖 50um+", "CA 없는 패치", "UNK"]
METHODS = {"base": ["cell_r50bt_frz_scr", "cell_r50bt_frz_s1", "cell_r50bt_frz_s2"],
           "ctx": ["cell_r50bt_frz_ctxallorgdec_s0", "cell_r50bt_frz_ctxallorgdec_s1", "cell_r50bt_frz_ctxallorgdec_s2"]}


def say(s=""):
    print(s, flush=True)


def fwd(t, x):
    k, f = t
    return torch.rot90(x.flip(-1) if f else x, k, dims=(-2, -1))


def inv(t, y):
    k, f = t
    y = torch.rot90(y, -k, dims=(-2, -1))
    return y.flip(-1) if f else y


@torch.no_grad()
def probs_pair(model, b, device, dt):
    """-> (no-TTA, TTA) softmax [B, C, H, W] float32."""
    x = b["cell_img"].to(device, non_blocking=True)
    kw = model_kwargs(model, b, device)
    first, acc = None, None
    for t in TRANSFORMS:
        kwt = dict(kw)
        if "ctx" in kwt:
            kwt["ctx"] = fwd(t, kw["ctx"])
        with torch.autocast("cuda", dtype=dt, enabled=dt is not None and device == "cuda"):
            logits = model(fwd(t, x), **kwt)
        p = inv(t, F.softmax(logits.float(), 1))
        first = p if first is None else first
        acc = p if acc is None else acc + p
    return first, acc / len(TRANSFORMS)


def peaks(probs, md, tmin):
    """[x, y, cls, conf, fg] of the fg peaks; filtering by fg > t == cell_probs_to_points(probs, md, t)."""
    fg = 1.0 - probs[L.CELL_BG]
    pk = peak_local_max(fg, min_distance=int(md), threshold_abs=float(tmin), exclude_border=False)
    if len(pk) == 0:
        return np.zeros((0, 5), np.float32)
    y, x = pk[:, 0], pk[:, 1]
    cell = probs[1:, y, x]
    return np.stack([x, y, cell.argmax(0) + 1, cell.max(0), fg[y, x]], 1).astype(np.float32)


def counts(pred, gt):
    out = np.zeros((2, 3), np.int64)
    for k, c in enumerate((TC, BC)):
        p = pred[pred[:, 2] == c]
        out[k] = match_one_class(p[:, [0, 1, 3]], gt[gt[:, 2] == c][:, :2])
    return out


def f1(c):
    tp, fp, n = c[..., 0], c[..., 1], c[..., 2]
    p = tp / (tp + fp + 1e-7)
    r = tp / (n + 1e-7)
    return 2 * p * r / (p + r + 1e-7)


def mf1(c):
    return 100 * f1(c).mean(-1)


def tc_hits(pred, gt):
    """Official greedy rule for TC only -> bool per GT point (True = this GT TC was found)."""
    hit = np.zeros(len(gt), bool)
    pi = np.nonzero(pred[:, 2] == TC)[0]
    gi = np.nonzero(gt[:, 2] == TC)[0]
    if len(pi) == 0 or len(gi) == 0:
        return hit
    d = np.linalg.norm(pred[pi, None, :2] - gt[None, gi, :2], axis=2)
    ok = d <= DISTANCE_CUTOFF
    for p in np.argsort(-pred[pi, 3]):
        nb = ok[p].nonzero()[0]
        if len(nb):
            g = nb[np.argmin(d[p, nb])]
            hit[gi[g]] = True
            ok[:, g] = False
    return hit


def tc_regions(root, sid, m, gt):
    """Region name and budding-candidate flag for every GT point (only TC rows are used)."""
    raw = np.array(Image.open(root / f"annotations/val/tissue/{sid}.png"))
    mask = L.tissue_raw_to_internal(raw[..., 0] if raw.ndim == 3 else raw)
    ca = mask == L.TISSUE_CA
    size = mask.shape[0]
    mpp_t = float(m.get("tissue", {}).get("resized_mpp_x") or 0.778)
    mpp_c = float(m.get("cell", {}).get("resized_mpp_x") or 0.2)
    x0 = m["patch_x_offset"] * size - size / 8
    y0 = m["patch_y_offset"] * size - size / 8
    tx = np.clip((x0 + gt[:, 0] / 4).astype(int), 0, size - 1)
    ty = np.clip((y0 + gt[:, 1] / 4).astype(int), 0, size - 1)
    reg = np.empty(len(gt), object)
    if not ca.any():
        reg[:] = "CA 없는 패치"
        d = np.full(len(gt), np.inf)
    else:
        sd = np.where(ca, -ndi.distance_transform_edt(ca), ndi.distance_transform_edt(~ca)) * mpp_t  # + outside
        d = sd[ty, tx]
        for k, v in enumerate(d):
            reg[k] = "CA 안" if v <= 0 else "CA 밖 0-20um" if v < 20 else "CA 밖 20-50um" if v < 50 else "CA 밖 50um+"
    reg[mask[ty, tx] == L.IGNORE_INDEX] = "UNK"
    # budding candidates: GT TC outside CA (patch has CA), clusters of <= 4 linked within 15 um
    bud = np.zeros(len(gt), bool)
    out_tc = np.nonzero((gt[:, 2] == TC) & np.isfinite(d) & (d > 0))[0]
    if len(out_tc):
        pts = gt[out_tc, :2]
        link = 15.0 / mpp_c
        dd = np.linalg.norm(pts[:, None] - pts[None], axis=2) <= link
        n, lab = _components(dd)
        sizes = np.bincount(lab, minlength=n)
        bud[out_tc[sizes[lab] <= 4]] = True
    return reg, bud


def _components(adj):
    n = len(adj)
    lab = -np.ones(n, int)
    c = 0
    for s in range(n):
        if lab[s] >= 0:
            continue
        stack = [s]
        lab[s] = c
        while stack:
            u = stack.pop()
            for v in np.nonzero(adj[u] & (lab < 0))[0]:
                lab[v] = c
                stack.append(v)
        c += 1
    return c, lab


CTX_DIR = None  # --ctx-dir: score the same models with other context maps (experiment B)


def load_run(exp, device):
    rdir = resolve("runs") / exp
    cfg = load_config(rdir / "config.yaml")
    if CTX_DIR and (cfg.get("data", {}).get("ctx") or {}).get("dir"):
        cfg["data"]["ctx"]["dir"] = CTX_DIR
    model = build_model(cfg, pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(rdir / "best.pt", map_location="cpu", weights_only=False)["model"])
    pp = json.loads((rdir / "postprocess.json").read_text())
    return cfg, model, (float(pp["threshold_abs"]), int(pp["min_distance"]))


def run_method(name, exps, thrs, mds, device, ens_only=False):
    runs = [(e, *load_run(e, device)) for e in exps if (resolve("runs") / e / "best.pt").exists()]
    if len(runs) < len(exps):
        say(f"{name}: only {len(runs)}/{len(exps)} runs found")
    if not runs:
        return None
    cfg = runs[0][1]
    pps = [r[3] for r in runs]
    thrs = sorted(set(thrs) | {t for t, _ in pps})
    mds = sorted(set(mds) | {m for _, m in pps})
    dt = AMP_DTYPES[cfg["train"].get("amp", "fp16")] if device == "cuda" else None
    root = resolve(cfg["data"]["root"])
    pairs = json.loads((root / "metadata.json").read_text())["sample_pairs"]
    n = len(runs)
    names = [f"s{k} 단일" for k in range(n)] + [f"s{k} 단일+TTA" for k in range(n)] + ["앙상블", "앙상블+TTA"]
    grids = {v: {} for v in names}
    organ, slide = {}, {}
    active = set(names[2 * n:]) if ens_only else set(names)   # ens_only: score only the two ensembles
    tc = {v: defaultdict(lambda: np.zeros(2, np.int64)) for v in names[: 2 * n] if v in active}  # region -> [found, total]
    seen = 0
    for b in make_loader(cfg, "val"):
        outs = [probs_pair(r[2], b, device, dt) for r in runs]
        single = [o[0] for o in outs]
        tta = [o[1] for o in outs]
        maps = single + tta + [sum(single) / n, sum(tta) / n]
        for i in range(b["cell_img"].shape[0]):
            sid = b["meta"][i]["id"]
            organ[sid] = b["meta"][i]["organ"]
            slide[sid] = pairs[sid]["slide_name"]
            gt = np.asarray(b["cell_points"][i].numpy(), np.float64).reshape(-1, 3)
            reg, bud = tc_regions(root, sid, pairs[sid], gt)
            for v, p in zip(names, maps):
                if v not in active:
                    continue
                pr = p[i].half().cpu().numpy().astype(np.float32)   # same rounding as engine/evaluate.infer
                g = np.zeros((len(thrs), len(mds), 2, 3), np.int64)
                cand = {md: peaks(pr, md, min(thrs)) for md in mds}
                for j, md in enumerate(mds):
                    a = cand[md]
                    for k, t in enumerate(thrs):
                        g[k, j] = counts(a[a[:, 4] > t][:, :4], gt)
                grids[v][sid] = g
                if v in tc:                      # single or single+TTA: TC recall with the run's own pp
                    t0, m0 = pps[names.index(v) % n]
                    a = cand[m0]
                    hit = tc_hits(a[a[:, 4] > t0][:, :4].astype(np.float64), gt)
                    for k in np.nonzero(gt[:, 2] == TC)[0]:
                        tc[v][reg[k]] += [hit[k], 1]
                        if bud[k]:
                            tc[v]["budding 후보"] += [hit[k], 1]
            seen += 1
            if seen % 20 == 0:
                say(f"  {name}: {seen} images")
    say(f"{name}: {n} runs, {seen} val images, run pp {pps}")
    return dict(names=names, grids=grids, organ=organ, slide=slide, thrs=thrs, mds=mds, pps=pps, n=n,
                tc={v: {k: list(map(int, x)) for k, x in d.items()} for v, d in tc.items()}, runs=[r[0] for r in runs])


def at(g, ids, k, j):
    return sum(g[i][k, j] for i in ids)


def summarize(res):
    thrs, mds, n = res["thrs"], res["mds"], res["n"]
    ids = sorted(res["slide"])
    slides = sorted(set(res["slide"].values()))
    half = set(np.random.default_rng(0).permutation(slides)[: len(slides) // 2])
    folds = [[i for i in ids if (res["slide"][i] in half) == f] for f in (True, False)]
    out = {}
    for vi, v in enumerate(res["names"]):
        g = res["grids"][v]
        if not g:
            continue
        S = sum(g[i] for i in ids)
        row = {}
        if vi < 2 * n:
            t0, m0 = res["pps"][vi % n]
            row["run_pp"] = float(mf1(S[thrs.index(t0), mds.index(m0)]))
            row["organ_run_pp"] = {}
            for o in sorted(set(res["organ"].values())):
                oi = [i for i in ids if res["organ"][i] == o]
                row["organ_run_pp"][o] = float(mf1(at(g, oi, thrs.index(t0), mds.index(m0))))
        cv = np.zeros((2, 3), np.int64)
        picks = []
        for f in range(2):
            tune, test = folds[1 - f], folds[f]
            if not tune or not test:
                continue
            A = sum(g[i] for i in tune)
            k, j = np.unravel_index(np.argmax(mf1(A)), A.shape[:2])
            cv += sum(g[i][k, j] for i in test)
            picks.append(f"thr {thrs[k]} md {mds[j]}")
        k, j = np.unravel_index(np.argmax(mf1(S)), S.shape[:2])
        row.update(cross_pp=float(mf1(cv)), cross_picks=" / ".join(picks),
                   allval_pp=float(mf1(S[k, j])), allval_pick=f"thr {thrs[k]} md {mds[j]}")
        out[v] = row
    return out


def nm_missing(summ, allres, name):
    n = allres[name]["n"]
    return any(v not in summ[name] for v in allres[name]["names"][:2 * n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, nargs="+", default=[0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6])
    ap.add_argument("--md", type=int, nargs="+", default=[7, 9, 11, 13, 15, 17])
    ap.add_argument("--out", default="runs/a2x_eval.json")
    ap.add_argument("--ctx-dir", default=None, help="override data.ctx.dir of every ctx model (e.g. data/ctx/oof_r50bt_frz_ttaval)")
    ap.add_argument("--ens-only", nargs="*", default=[], help="method names scored only as seed ensembles")
    ap.add_argument("--methods", nargs="*", default=None,
                    help="name=exp_s0,exp_s1,exp_s2 ... ; the first one is the reference (default: base, ctx)")
    args = ap.parse_args()
    global CTX_DIR
    CTX_DIR = args.ctx_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    methods = dict(m.split("=", 1) for m in args.methods) if args.methods else None
    methods = {k: v.split(",") for k, v in methods.items()} if methods else METHODS
    allres, summ = {}, {}
    for name, exps in methods.items():
        r = run_method(name, exps, args.thr, args.md, device, ens_only=name in args.ens_only)
        if r is not None:
            allres[name] = r
            summ[name] = summarize(r)
    if not summ:
        say("no runs found")
        return

    say("\n## 1. mF1 (seed 평균; '교차' = val 절반에서 고르고 나머지 절반에서 채점)")
    say("| 모델 | 방법 | run 후처리 | 교차 후처리 | val 전체로 고름 (참고) |")
    say("|---|---|---|---|---|")
    for name, s in summ.items():
        n = allres[name]["n"]
        names = allres[name]["names"]
        for label, vs in (("단일", names[:n]), ("단일+TTA", names[n:2 * n]), ("seed 앙상블", [names[2 * n]]),
                          ("seed 앙상블+TTA", [names[2 * n + 1]])):
            vs = [v for v in vs if v in s]
            if not vs:
                continue
            rp = [s[v]["run_pp"] for v in vs if "run_pp" in s[v]]
            say(f"| {name} | {label} | " + (f"{np.mean(rp):.2f}" if rp else "–") +
                f" | {np.mean([s[v]['cross_pp'] for v in vs]):.2f} | {np.mean([s[v]['allval_pp'] for v in vs]):.2f} |")
    say("\nseed별 (run 후처리): " + " | ".join(
        f"{name} {v} {s[v]['run_pp']:.2f}" for name, s in summ.items() for v in allres[name]["names"][:2 * allres[name]["n"]]
        if v in s))
    for name, s in summ.items():
        for v, row in s.items():
            say(f"{name} {v}: 교차 고른 값 {row['cross_picks']} | val 전체 {row['allval_pick']}")

    names_m = list(summ)
    ref = names_m[0]
    for name in names_m[1:]:
        n = allres[name]["n"]
        if allres[ref]["n"] != n or nm_missing(summ, allres, name) or nm_missing(summ, allres, ref):
            say(f"\n(장기별 비교 생략: {ref} {allres[ref]['n']} seeds vs {name} {n} seeds)")
            continue
        nr, nm = allres[ref]["names"], allres[name]["names"]
        rs = [summ[ref][nr[k]]["run_pp"] for k in range(n)]
        ms = [summ[name][nm[k]]["run_pp"] for k in range(n)]
        mt = [summ[name][nm[n + k]]["run_pp"] for k in range(n)]
        say(f"\n## 2. {name} vs {ref} (run 후처리; seed별)")
        say(f"전체: {ref} " + " / ".join(f"{x:.2f}" for x in rs) + f" | {name} " + " / ".join(f"{x:.2f}" for x in ms)
            + f" | 차이 {np.mean(ms) - np.mean(rs):+.2f} (" + " / ".join(f"{a - b:+.2f}" for a, b in zip(ms, rs)) + ")"
            + f" | {name} TTA 효과 {np.mean(mt) - np.mean(ms):+.2f}")
        say("장기별 — 기준 ②: 1점 넘게 떨어지는 장기가 없어야 함")
        say(f"| 장기 | {ref} | {name} | {name}+TTA | {name} − {ref} | {name}+TTA − {name} |")
        say("|---|---|---|---|---|---|")
        for o in summ[name][nm[0]]["organ_run_pp"]:
            r_ = [summ[ref][nr[k]]["organ_run_pp"][o] for k in range(n)]
            c_ = [summ[name][nm[k]]["organ_run_pp"][o] for k in range(n)]
            t_ = [summ[name][nm[n + k]]["organ_run_pp"][o] for k in range(n)]
            d1 = [c - r for c, r in zip(c_, r_)]
            d2 = [t - c for t, c in zip(t_, c_)]
            say(f"| {o} | {np.mean(r_):.2f} | {np.mean(c_):.2f} | {np.mean(t_):.2f} | {np.mean(d1):+.2f} ("
                + " / ".join(f"{x:+.1f}" for x in d1) + f") | {np.mean(d2):+.2f} (" + " / ".join(f"{x:+.1f}" for x in d2) + ") |")

    say("\n## 3. 정답 TC를 찾은 비율 (run 후처리, seed 합) — CA 밖 종양세포 손실 확인")
    keys = REGIONS + ["budding 후보"]
    say("| 모델 | " + " | ".join(keys) + " |")
    say("|---|" + "---|" * len(keys))
    for name in allres:
        n = allres[name]["n"]
        names = allres[name]["names"]
        for label, vs in (("단일", names[:n]), ("단일+TTA", names[n:2 * n])):
            vs = [v for v in vs if v in allres[name]["tc"]]
            if not vs:
                continue
            cells = []
            for k in keys:
                f = sum(allres[name]["tc"][v].get(k, [0, 0])[0] for v in vs)
                t = sum(allres[name]["tc"][v].get(k, [0, 0])[1] for v in vs)
                cells.append(f"{100 * f / t:.1f}% ({t // n})" if t else "–")
            say(f"| {name} {label} | " + " | ".join(cells) + " |")
    say("(괄호 = seed당 정답 TC 수)")

    keep = {name: {k: allres[name][k] for k in ("runs", "pps", "thrs", "mds", "tc")} for name in allres}
    json.dump({"summary": summ, "detail": keep}, open(resolve(args.out), "w"), ensure_ascii=False, indent=1, default=str)
    say(f"\nwritten {resolve(args.out)}")


if __name__ == "__main__":
    main()
