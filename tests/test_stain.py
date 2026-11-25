"""Stream B stain tools (numpy only, no GPU / data needed)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ocelot.data.stain import (HEDJitter, Macenko, RandStainNA, StainAug, hed_to_rgb, lab_stats, rgb_to_hed)

ROOT = Path(__file__).resolve().parents[1]


def he_image(seed=0, size=128, h_scale=1.0, e_scale=1.0, white_frac=0.2):
    """Synthetic H&E-like image built in HED space: nuclei (H blobs) on eosin stroma + white background."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    h = np.zeros((size, size))
    for _ in range(40):
        cx, cy, r = rng.integers(0, size, 2).tolist() + [rng.integers(3, 7)]
        h += 0.08 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))
    e = 0.04 + 0.02 * rng.random((size, size))
    hed = np.stack([h * h_scale, e * e_scale, np.zeros_like(h)], -1)
    hed[: int(size * white_frac)] = 0  # white strip
    return (hed_to_rgb(hed) * 255).round().astype(np.uint8)


def test_hed_matches_skimage():
    skc = pytest.importorskip("skimage.color")
    img = he_image()
    np.testing.assert_allclose(rgb_to_hed(img), skc.rgb2hed(img), atol=1e-8)
    hed = skc.rgb2hed(img)
    np.testing.assert_allclose(hed_to_rgb(hed), skc.hed2rgb(hed), atol=1e-8)


def test_hed_jitter_identity_and_effect():
    img = he_image()
    rng = np.random.default_rng(0)
    same = HEDJitter(p=1.0, sigma=0.0, bias=0.0)(img, rng)
    assert np.abs(same.astype(int) - img).max() <= 1          # round trip
    assert HEDJitter(p=0.0)(img, rng) is img                   # off
    out = HEDJitter(p=1.0, sigma=0.2, bias=0.03)(img, rng)
    assert out.shape == img.shape and out.dtype == np.uint8 and np.abs(out.astype(int) - img).mean() > 1


def test_randstainna_hits_target_stats():
    pytest.importorskip("skimage")
    img = he_image()
    target_m, target_s = np.array([60.0, 20.0, -10.0]), np.array([15.0, 8.0, 6.0])
    stats = {"mean_mean": target_m, "mean_std": np.zeros(3), "std_mean": target_s, "std_std": np.zeros(3)}
    out = RandStainNA(stats, p=1.0)(img, np.random.default_rng(0))
    m, s = lab_stats(out)
    np.testing.assert_allclose(m, target_m, atol=2.0)   # gamut clipping + uint8 rounding
    np.testing.assert_allclose(s, target_s, atol=2.0)


def test_macenko_maps_restained_image_to_reference():
    ref = he_image(0)
    other = he_image(0, h_scale=1.6, e_scale=0.6)      # same tissue, different staining
    m = Macenko().fit(ref)
    out = m.transform(other)
    tissue = rgb_to_hed(ref)[..., 0] > 0.01
    err_before = np.abs(other.astype(float) - ref)[tissue].mean()
    err_after = np.abs(out.astype(float) - ref)[tissue].mean()
    assert err_after < 0.5 * err_before, (err_before, err_after)
    assert np.abs(m.transform(ref).astype(float) - ref)[tissue].mean() < 6   # reference ~ unchanged
    blank = np.full((64, 64, 3), 250, np.uint8)
    assert m.transform(blank) is blank                                       # no tissue -> unchanged
    json.dumps(m.state())


def test_stain_aug_from_config(tmp_path, monkeypatch):
    assert not StainAug({}, "cell").enabled
    assert not StainAug({"hed": {"p": 0.0}}, "cell").enabled
    a = StainAug({"hed": {"p": 1.0, "sigma": 0.1, "bias": 0.01}}, "cell")
    assert a.enabled and a(he_image(), np.random.default_rng(0)).dtype == np.uint8
    import ocelot.data.stain as ST
    stats = {"cell": {"mean_mean": [70, 15, -8], "mean_std": [3, 2, 2], "std_mean": [12, 6, 5], "std_std": [1, 1, 1]}}
    monkeypatch.setattr(ST, "load_randstainna_stats", lambda path: stats)
    b = StainAug({"randstainna": {"p": 1.0, "stats_file": "x.yaml"}}, "cell")
    assert b.enabled and b(he_image(), np.random.default_rng(0)).shape == (128, 128, 3)


# ------------------------------------------------------------------ scripts
def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eta_squared():
    S = _load_script("stain_stats")
    assert S.eta_squared([1, 1, 5, 5], ["a", "a", "b", "b"]) == pytest.approx(1.0)
    assert S.eta_squared([1, 5, 1, 5], ["a", "a", "b", "b"]) == pytest.approx(0.0)


def test_stain_stats_end_to_end(tmp_path):
    pd = pytest.importorskip("pandas")
    from PIL import Image
    S = _load_script("stain_stats")
    root = tmp_path / "data"
    meta = {}
    for split, n in (("train", 6), ("val", 2)):
        for k in ("cell", "tissue"):
            (root / f"images/{split}/{k}").mkdir(parents=True)
        for j in range(n):
            i = f"{split[0]}{j:02d}"
            organ = "kidney" if j % 2 else "bladder"
            scale = 1.5 if organ == "kidney" else 0.8
            for k in ("cell", "tissue"):
                Image.fromarray(he_image(j, 64, h_scale=scale, white_frac=0.1)).save(root / f"images/{split}/{k}/{i}.jpg")
            meta[i] = {"organ": organ}
    (root / "metadata.json").write_text(json.dumps({"sample_pairs": meta}))
    out, stats = tmp_path / "reports", tmp_path / "rsn.yaml"
    import sys
    argv = sys.argv
    sys.argv = ["x", "--root", str(root), "--workers", "1", "--out", str(out), "--stats-out", str(stats)]
    try:
        S.main()
    finally:
        sys.argv = argv
    df = pd.read_csv(out / "stain_stats.csv")
    assert len(df) == 16 and set(df.organ) == {"kidney", "bladder"}
    assert df[df.organ == "kidney"].H_mean.mean() > df[df.organ == "bladder"].H_mean.mean()
    md = (out / "stain_stats.md").read_text()
    assert "η²" in md and "Macenko reference candidates" in md
    import yaml
    st = yaml.safe_load(stats.read_text())
    assert st["cell"]["n_images"] == 6 and len(st["tissue"]["mean_mean"]) == 3   # train only
    assert (out / "figures/stain_hed_by_organ.png").exists()


def test_compare_stream_b(tmp_path):
    C = _load_script("compare_stream_b")

    def put(exp, **m):
        d = tmp_path / exp / "eval_val"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps(m))

    org = lambda **kw: {o: ({"mf1": v} if "cell" in kw.get("_t", "cell") else {"miou": v}) for o, v in kw.items() if o != "_t"}
    put("cell_r50bt_s0", mf1=0.674, f1_tc=0.745, f1_bc=0.603, precision_bc=0.494, by_organ=org(kidney=0.63, bladder=0.62))
    put("tissue_r50bt_s0", miou=0.832, by_organ=org(_t="t", kidney=0.80, bladder=0.75))
    put("cell_r50bt_hed_s0", mf1=0.680, f1_tc=0.75, f1_bc=0.61, precision_bc=0.52, by_organ=org(kidney=0.65, bladder=0.64))
    put("tissue_r50bt_hed_s0", miou=0.835, by_organ=org(_t="t", kidney=0.81, bladder=0.76))
    put("cell_r50bt_cj0_s0", mf1=0.690, f1_tc=0.75, f1_bc=0.63, precision_bc=0.52, by_organ=org(kidney=0.7, bladder=0.6))
    put("tissue_r50bt_cj0_s0", miou=0.820, by_organ=org(_t="t", kidney=0.8, bladder=0.7))
    md = C.build(tmp_path, ["hed", "cj0", "macA"], 0)
    lines = {}
    for l in md.splitlines():                       # first table only (per-organ tables repeat the names)
        if l.startswith("| "):
            lines.setdefault(l.split("|")[1].strip(), l)
    assert "**SHARE**" in lines["hed"]
    assert lines["cj0"].rstrip(" |").endswith("no")            # mF1 up but mIoU down -> not shared
    assert "incomplete" in lines["macA"]
    assert "+0.60" in lines["hed"] and "(+2.0)" in md
