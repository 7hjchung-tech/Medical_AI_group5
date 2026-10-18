import importlib.util
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from ocelot.data.labels import IGNORE_INDEX, cell_internal_to_raw
from ocelot.metrics.cell_f1 import CellF1, cell_f1
from ocelot.metrics.tissue_miou import TissueIoU

OFFICIAL_SHA = "fb1f722fe9f1504949a2991e88dd5972aafd9bc3"
OFFICIAL_URL = f"https://raw.githubusercontent.com/lunit-io/ocelot23algo/{OFFICIAL_SHA}/evaluation/eval.py"


def gt_points(n=50, seed=0, size=1024):
    rng = np.random.default_rng(seed)
    # spread points so that nearest-neighbour distance > 40 px (unambiguous matching)
    grid = np.stack(np.meshgrid(np.arange(20, size - 20, 45), np.arange(20, size - 20, 45)), -1).reshape(-1, 2)
    xy = grid[rng.choice(len(grid), n, replace=False)]
    return np.concatenate([xy, rng.integers(1, 3, (n, 1))], 1)


def as_pred(gt, conf=0.9):
    return np.concatenate([gt.astype(float), np.full((len(gt), 1), conf)], 1)


# ------------------------------------------------------------------ cell F1
def test_perfect():
    g = gt_points()
    r = cell_f1([as_pred(g)], [g])
    assert r["mf1"] == pytest.approx(1, abs=1e-6) and r["f1_tc"] == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize("shift,tp", [(14, True), (15, True), (16, False)])
def test_distance_cutoff(shift, tp):
    g = np.array([[100, 100, 1], [500, 500, 2]])
    p = as_pred(g)
    p[:, 0] += shift
    r = cell_f1([p], [g])
    if tp:
        assert r["tp_tc"] == 1 and r["tp_bc"] == 1 and r["fp_tc"] == 0 and r["fn_tc"] == 0
    else:
        assert r["tp_tc"] == 0 and r["fp_tc"] == 1 and r["fn_tc"] == 1 and r["fp_bc"] == 1 and r["fn_bc"] == 1


def test_diagonal_shift():
    g = np.array([[100, 100, 1]])
    p = as_pred(np.array([[110, 111, 1]]))  # dist 14.87 -> TP
    assert cell_f1([p], [g])["tp_tc"] == 1
    p = as_pred(np.array([[111, 111, 1]]))  # dist 15.56 -> FP
    assert cell_f1([p], [g])["fp_tc"] == 1


def test_wrong_class():
    g = np.array([[100, 100, 1]])
    p = as_pred(np.array([[100, 100, 2]]))
    r = cell_f1([p], [g])
    assert r["fn_tc"] == 1 and r["fp_bc"] == 1 and r["tp_tc"] == 0 and r["tp_bc"] == 0 and r["mf1"] < 1e-6


def test_greedy_by_confidence():
    g = np.array([[100, 100, 1]])
    p = np.array([[105, 100, 1, 0.2], [110, 100, 1, 0.9]])  # higher-conf (farther) pred gets the GT
    m = CellF1()
    m.update(p, g)
    assert m.counts[1].tolist() == [1, 1, 1]


def test_empty_cases():
    g = np.array([[100, 100, 1]])
    assert cell_f1([np.zeros((0, 4))], [g])["fn_tc"] == 1
    r = cell_f1([as_pred(g)], [np.zeros((0, 3))])
    assert r["fp_tc"] == 1 and r["f1_tc"] == 0
    r = cell_f1([np.zeros((0, 4))], [np.zeros((0, 3))])
    assert r["mf1"] == 0  # official formula: 0/(0+1e-7) -> 0


def test_accumulates_over_dataset():
    g1, g2 = np.array([[100, 100, 1]]), np.array([[100, 100, 1], [300, 300, 1]])
    p1, p2 = as_pred(g1), as_pred(g2[:1])
    r = cell_f1([p1, p2], [g1, g2])
    assert (r["tp_tc"], r["fp_tc"], r["fn_tc"]) == (2, 0, 1)
    assert r["recall_tc"] == pytest.approx(2 / 3, abs=1e-6)


# ------------------------------------------------------------------ official equivalence
@pytest.fixture(scope="module")
def official(tmp_path_factory):
    path = tmp_path_factory.mktemp("official") / "ocelot_official_eval.py"
    try:
        path.write_bytes(urllib.request.urlopen(OFFICIAL_URL, timeout=20).read())
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cannot download official eval.py: {e}")
    src = path.read_text()
    path.write_text("import json\n" + src)  # official file uses json without importing it
    spec = importlib.util.spec_from_file_location("ocelot_official_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_official(mod, preds, gts):
    """preds/gts in INTERNAL ids -> official json format (raw ids 1=BC, 2=TC)."""
    to_json = lambda arrs, is_pred: [  # noqa: E731
        {"name": f"image_{i}", "point": [int(p[0]), int(p[1]), int(cell_internal_to_raw(int(p[2])))],
         "probability": float(p[3]) if is_pred else 1.0}
        for i, a in enumerate(arrs) for p in a]
    pj, gj = to_json(preds, True), to_json(gts, False)
    mod._check_validity(pj)
    mod._check_validity(gj)
    pa, ga = mod._convert_format(pj, gj, len(gts))
    res = mod._preprocess_distance_and_confidence(pa, ga)
    out = {}
    for c, name in mod.CLS_IDX_TO_NAME.items():
        out[name] = mod._calc_scores(res, c, mod.DISTANCE_CUTOFF)
    return out


def random_case(seed, n_img=20):
    rng = np.random.default_rng(seed)
    preds, gts = [], []
    for _ in range(n_img):
        ng, npd = rng.integers(0, 80), rng.integers(0, 100)
        g = np.concatenate([rng.integers(0, 1024, (ng, 2)), rng.integers(1, 3, (ng, 1))], 1)
        # predictions: jittered GT copies (some with flipped class) + random clutter, dense enough for conflicts
        base = g[rng.choice(len(g), min(npd, len(g)), replace=False)] if len(g) else np.zeros((0, 3), int)
        jit = base.copy()
        jit[:, :2] = np.clip(jit[:, :2] + rng.integers(-20, 21, (len(base), 2)), 0, 1023)
        flip = rng.random(len(jit)) < 0.15
        jit[flip, 2] = 3 - jit[flip, 2]
        clutter = np.concatenate([rng.integers(0, 1024, (npd // 3, 2)), rng.integers(1, 3, (npd // 3, 1))], 1)
        xyz = np.concatenate([jit, clutter])
        conf = np.round(rng.random((len(xyz), 1)), 2)  # rounding -> ties in confidence
        preds.append(np.concatenate([xyz, conf], 1))
        gts.append(g)
    return preds, gts


@pytest.mark.parametrize("seed", range(5))
def test_matches_official(official, seed):
    preds, gts = random_case(seed)
    ours = cell_f1(preds, gts)
    off = run_official(official, preds, gts)
    for name, key in (("TC", "tc"), ("BC", "bc")):
        p, r, f = off[name]
        assert round(ours[f"precision_{key}"], 4) == p
        assert round(ours[f"recall_{key}"], 4) == r
        assert round(ours[f"f1_{key}"], 4) == f
    assert ours["mf1_official_rounded"] == pytest.approx((off["TC"][2] + off["BC"][2]) / 2, abs=1e-12)


# ------------------------------------------------------------------ tissue mIoU
def test_miou_perfect_and_unk():
    rng = np.random.default_rng(0)
    gt = rng.integers(0, 2, (2, 64, 64))
    gt[:, :10] = IGNORE_INDEX
    m = TissueIoU()
    pred = np.where(gt == IGNORE_INDEX, 0, gt)
    m.update(pred, gt)
    assert m.compute()["miou"] == pytest.approx(1.0)
    # UNK region: any prediction leaves the score unchanged
    for fill in (0, 1):
        m2 = TissueIoU()
        p2 = pred.copy()
        p2[:, :10] = fill
        m2.update(p2, gt)
        assert m2.compute()["miou"] == pytest.approx(1.0)


def test_miou_known_value():
    gt = np.array([[0, 0, 1, 1]])
    pred = np.array([[0, 1, 1, 1]])
    r = TissueIoU()
    r.update(pred, gt)
    r = r.compute()
    assert r["iou_bg"] == pytest.approx(1 / 2) and r["iou_ca"] == pytest.approx(2 / 3)
    assert r["miou"] == pytest.approx((1 / 2 + 2 / 3) / 2)


def test_miou_dataset_level_accumulation():
    m = TissueIoU()
    m.update(np.array([[0, 0]]), np.array([[0, 0]]))
    m.update(np.array([[1, 1]]), np.array([[1, 0]]))
    r = m.compute()  # cm: bg->bg 2, bg->ca 1, ca->ca 1
    assert r["iou_bg"] == pytest.approx(2 / 3) and r["iou_ca"] == pytest.approx(1 / 2)
    assert r["miou_per_image"] == pytest.approx((1.0 + 0.25) / 2)  # img2: bg 0/1, ca 1/2 -> 0.25
