import json
import math

import numpy as np
import pytest

from ocelot.data.labels import CELL_BC, CELL_TC
from ocelot.metrics.cell_f1 import CellF1
from ocelot.metrics.diagnostics import (BIN_NAMES, CellDiagnostics, diagnostics_to_markdown, jsonable, load_contexts,
                                        make_context, signed_ca_distance_um)

TC, BC = CELL_TC, CELL_BC


@pytest.fixture(autouse=True)
def nominal_mpp(monkeypatch):
    """Geometry tests below are written for the nominal 0.8 um tissue pixel."""
    import ocelot.metrics.diagnostics as D
    monkeypatch.setattr(D, "TISSUE_UM_PER_PX", 0.8)


def pts(*rows):
    return np.array(rows, dtype=float).reshape(-1, 3)


def preds(*rows):  # (x, y, cls, conf)
    return np.array(rows, dtype=float).reshape(-1, 4)


# ------------------------------------------------------------------ consistency with the official metric
def test_matches_official_counts():
    rng = np.random.default_rng(0)
    off, diag = CellF1(), CellDiagnostics()
    for _ in range(20):
        n_gt, n_pred = rng.integers(5, 60), rng.integers(5, 80)
        gt = np.c_[rng.integers(0, 400, (n_gt, 2)), rng.integers(1, 3, n_gt)]
        pr = np.c_[rng.integers(0, 400, (n_pred, 2)), rng.integers(1, 3, n_pred), rng.random(n_pred)]
        off.update(pr, gt)
        diag.update(pr, gt, organ="kidney")
    ref, res = off.compute(), diag.to_dict()["overall"]
    for name in ("tc", "bc"):
        for k in ("tp", "fp", "fn"):
            assert res[f"{k}_{name}"] == ref[f"{k}_{name}"]
        assert res[f"f1_{name}"] == pytest.approx(ref[f"f1_{name}"])
        assert res[f"precision_{name}"] == pytest.approx(ref[f"precision_{name}"])
        # every FP / FN is assigned to exactly one cause
        assert res[f"fp_{name}"] == sum(res[f"fp_{name}_{k}"] for k in ("dup", "wrong_class", "spurious"))
        assert res[f"fn_{name}"] == sum(res[f"fn_{name}_{k}"] for k in ("wrong_class", "missed"))
    assert res["mf1"] == pytest.approx(ref["mf1"])
    assert diag.to_dict()["by_organ"]["kidney"]["tp_tc"] == ref["tp_tc"]


# ------------------------------------------------------------------ error decomposition
def test_wrong_class_fp_and_fn():
    gt = pts([100, 100, TC])
    pr = preds([103, 100, BC, 0.9])  # right place, wrong class
    r = _one(pr, gt)
    assert (r["fp_bc"], r["fp_bc_wrong_class"], r["fn_tc"], r["fn_tc_wrong_class"]) == (1, 1, 1, 1)
    assert (r["ag_tp"], r["ag_fp"], r["ag_fn"]) == (1, 0, 0)          # detection is perfect
    assert r["conf_tc_bc"] == 1 and r["cls_acc"] == 0 and r["tc_as_bc_rate"] == 1
    assert r["ag_f1"] == pytest.approx(1, abs=1e-6) and r["f1_bc"] == 0 and r["f1_tc"] == 0


def test_dup_and_spurious_fp():
    gt = pts([100, 100, TC])
    pr = preds([100, 100, TC, 0.9], [104, 100, TC, 0.5], [300, 300, BC, 0.8])
    r = _one(pr, gt)
    assert (r["tp_tc"], r["fp_tc"], r["fp_tc_dup"]) == (1, 1, 1)
    assert (r["fp_bc"], r["fp_bc_spurious"], r["fp_bc_wrong_class"]) == (1, 1, 0)
    assert r["fp_bc_spurious_frac"] == 1
    assert (r["ag_tp"], r["ag_fp"]) == (1, 2)


def test_missed_fn_and_empty_inputs():
    r = _one(preds(), pts([10, 10, BC], [200, 200, TC]))
    assert (r["fn_bc_missed"], r["fn_tc_missed"], r["ag_fn"]) == (1, 1, 2)
    r = _one(preds([10, 10, TC, 0.9]), pts())
    assert (r["fp_tc_spurious"], r["ag_fp"]) == (1, 1)
    r = _one(preds(), pts())
    assert math.isnan(r["mf1"]) and math.isnan(r["cls_acc"])


def _one(pr, gt, **kw):
    d = CellDiagnostics()
    d.update(pr, gt, **kw)
    return d.to_dict()["overall"]


# ------------------------------------------------------------------ distance to the CA boundary
def half_ca_mask(n=1024, split=512):
    m = np.zeros((n, n), dtype=np.uint8)
    m[:, :split] = 1  # CA = columns 0..511, BG = 512..1023
    return m


def test_signed_distance_values():
    d = signed_ca_distance_um(half_ca_mask())
    assert d[0, 511] == pytest.approx(0.8 * 1)      # CA pixel next to the boundary: 1 px to the nearest BG
    assert d[0, 512] == pytest.approx(-0.8 * 1)     # BG pixel next to the boundary
    assert d[0, 0] == pytest.approx(0.8 * 512)
    assert d[0, 1023] == pytest.approx(-0.8 * 512)


def test_distance_bins_with_fov_mapping():
    ctx = make_context(half_ca_mask(), (0.5, 0.5))  # cell x -> tissue col 384 + x / 4
    xs = [0, 480, 512, 1000]                          # tissue cols 384, 504, 512, 634
    got = [BIN_NAMES[b] for b in ctx.bins(np.array([[x, 500] for x in xs]))]
    assert got == ["in>100", "in0-20", "out0-20", "out50-100"]


def test_unk_and_degenerate_masks():
    m = half_ca_mask()
    m[:, 600:700] = 255
    ctx = make_context(m, (0.5, 0.5))
    assert BIN_NAMES[ctx.bins(np.array([[4 * (650 - 384), 500]]))[0]] == "unk"
    none = make_context(np.zeros((1024, 1024), np.uint8), (0.5, 0.5))
    assert BIN_NAMES[none.bins(np.array([[10, 10]]))[0]] == "out>100"
    allca = make_context(np.ones((1024, 1024), np.uint8), (0.5, 0.5))
    assert BIN_NAMES[allca.bins(np.array([[10, 10]]))[0]] == "in>100"


def test_per_bin_tp_fp_fn_assignment():
    ctx = make_context(half_ca_mask(), (0.5, 0.5))
    gt = pts([0, 500, TC], [1000, 500, BC], [480, 500, TC])
    pr = preds([0, 500, TC, 0.9],        # TP in in>100
               [1000, 500, TC, 0.9],     # BC predicted as TC: FP_TC (wrong class) in out50-100, BC GT is FN
               [300, 900, BC, 0.8])      # spurious FP_BC inside CA
    d = CellDiagnostics()
    d.update(pr, gt, organ="bladder", context=ctx)
    res = d.to_dict()
    b = res["by_distance_bin"]
    assert b["in>100"]["tp_tc"] == 1 and b["in>100"]["fp_bc_spurious"] == 0
    assert b["out50-100"]["fp_tc_wrong_class"] == 1 and b["out50-100"]["fn_bc_wrong_class"] == 1
    assert b["in0-20"]["fn_tc_missed"] == 1
    assert sum(g["tp_tc"] for g in b.values()) == res["overall"]["tp_tc"]
    assert sum(g["fp_bc"] for g in b.values()) == res["overall"]["fp_bc"]
    assert sum(g["fn_tc"] for g in b.values()) == res["overall"]["fn_tc"]
    assert res["by_organ"]["bladder"]["fp_bc"] == res["overall"]["fp_bc"]


# ------------------------------------------------------------------ reporting / loading
def test_report_and_json():
    ctx = make_context(half_ca_mask(), (0.5, 0.5))
    d = CellDiagnostics()
    d.update(preds([0, 500, TC, 0.9]), pts([0, 500, TC]), organ="kidney", context=ctx)
    res = d.to_dict()
    md = diagnostics_to_markdown(res, "test")
    assert "Per organ" in md and "in>100" in md and "kidney" in md
    json.dumps(jsonable(res))  # NaN -> None


def test_load_contexts(tmp_path):
    from PIL import Image
    (tmp_path / "annotations/val/tissue").mkdir(parents=True)
    raw = np.full((1024, 1024), 1, np.uint8)   # raw: 1 = BG, 2 = CA, 255 = UNK
    raw[:, :512] = 2
    Image.fromarray(raw).save(tmp_path / "annotations/val/tissue/001.png")
    (tmp_path / "metadata.json").write_text(json.dumps(
        {"sample_pairs": {"001": {"organ": "kidney", "patch_x_offset": 0.5, "patch_y_offset": 0.5}}}))
    ctx = load_contexts(tmp_path, "val", ["001"])["001"]
    assert [BIN_NAMES[b] for b in ctx.bins(np.array([[0, 500], [512, 500]]))] == ["in>100", "out0-20"]
