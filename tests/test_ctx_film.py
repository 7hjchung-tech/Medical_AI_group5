"""A-2 ctx: tissue-context maps, dataset alignment, zero-init FiLM, folds."""
import copy

import numpy as np
import pytest
import torch

from ocelot.data import tissue_ctx as T
from ocelot.data.dataset import OcelotDataset
from ocelot.data.folds import fold_train_ids, train_folds
from ocelot.models.build import build_model
from ocelot.utils import load_config, resolve

CFG = load_config("configs/base.yaml")
ROOT = resolve(CFG["data"]["root"])
HAS_DATA = (ROOT / "metadata.json").exists()


def disk(r, c=512, n=1024):
    yy, xx = np.mgrid[:n, :n]
    return (((yy - c) ** 2 + (xx - c) ** 2) < r * r).astype(np.float32)


def test_context_channels_on_disk():
    mpp = 0.778
    m = T.context_maps(disk(100), mpp)
    assert m.shape == (len(T.CHANNELS), 1024, 1024)
    assert m[1, 512, 512] * 100 == pytest.approx(100 * mpp, abs=1.0)      # center: +R µm inside
    assert m[1, 512, 700] * 100 == pytest.approx(-(700 - 612) * mpp, abs=1.5)   # outside: negative
    assert m[1, 0, 0] < 0 and m[0, 0, 0] == 0
    assert m[2, 512, 512] > m[4, 512, 512]                                    # wider blur dilutes a small disk
    assert np.expm1(m[6, 512, 512]) == pytest.approx(1.0, abs=0.05)           # one component in the window
    many = np.zeros((1024, 1024), np.float32)
    many[::64, ::64] = 1                                                      # many tiny islands: fragmented
    mm = T.context_maps(T.ndi.binary_dilation(many, iterations=8).astype(np.float32), mpp)
    assert np.expm1(mm[6, 512, 512]) > 5 and mm[5, 512, 512] > m[5, 512, 612]
    assert T.context_maps(np.ones((1024, 1024)), mpp)[1].min() == T.SDIST_CLIP_UM / 100


def test_wide_blur_matches_exact():
    rng = np.random.default_rng(0)
    a = (T.ndi.gaussian_filter(rng.random((1024, 1024)), 8) > 0.5).astype(np.float32)
    for s in (100 / 0.778, 250 / 0.778):
        assert np.abs(T._blur(a, s) - T.ndi.gaussian_filter(a, s)).max() < 1e-3


def test_fov_box():
    assert T.fov_box((0.5, 0.5)) == (384, 384)
    assert T.fov_box((0.625, 0.375)) == (512, 256)
    assert T.fov_box((0.99, 0.0)) == (768, 0)


@pytest.mark.skipif(not HAS_DATA, reason="OCELOT data not available")
def test_folds_disjoint_stratified():
    f = train_folds(ROOT, 5, 0)
    ids = sum(f, [])
    assert len(ids) == len(set(ids)) == 400 and [len(x) for x in f] == [80] * 5
    assert set(fold_train_ids(ROOT, 5, 2)) == set(ids) - set(f[2])


@pytest.mark.skipif(not HAS_DATA, reason="OCELOT data not available")
def test_dataset_ctx_follows_cell_geometry(tmp_path):
    """Fake context = disks around the GT cells (at 1/4 res). After flips / rot90 / random crop / random zoom
    every returned cell point must still sit on the returned context."""
    from ocelot.data.dataset import read_cell_csv
    from ocelot.data.labels import points_to_disk_mask
    ids = sorted(p.stem for p in (ROOT / "images/train/cell").glob("*.jpg"))[:6]
    (tmp_path / "train").mkdir()
    for i in ids:
        pts = read_cell_csv(ROOT / f"annotations/train/cell/{i}.csv")
        m = (points_to_disk_mask(pts, 1024, 1024, 8) > 0).astype(np.float32)
        small = m.reshape(256, 4, 256, 4).mean((1, 3))
        np.save(tmp_path / "train" / f"{i}.npy", np.stack([small, 1 - small]).astype(np.float16))
    d = copy.deepcopy(CFG["data"])
    d["aug"].update(hflip=0.5, vflip=0.5, rot90=0.5, scale={"p": 1.0, "range": [0.8, 1.25]})
    d["ctx"] = {"dir": str(tmp_path), "channels": [0, 1]}
    ds = OcelotDataset("train", "cell", d, augment=True, ids=ids)
    torch.manual_seed(0)
    hit, n = 0, 0
    for _ in range(4):
        for k in range(len(ds)):
            s = ds[k]
            c = s["cell_ctx"]
            assert c.shape == (2, d["crop_size"] // 4, d["crop_size"] // 4)
            assert torch.allclose(c.sum(0), torch.ones_like(c[0]), atol=1e-2)
            for x, y, _ in s["cell_points"].tolist():
                hit += c[0, y // 4, x // 4] > 0.3
                n += 1
    assert n > 100 and hit / n > 0.97, (hit, n)
    # val (no aug): returned unchanged at 256²
    dv = OcelotDataset("train", "cell", d, augment=False, ids=ids[:1])
    ref = torch.from_numpy(np.load(tmp_path / "train" / f"{ids[0]}.npy").astype(np.float32))
    assert torch.equal(dv[0]["cell_ctx"], ref)


def ctx_cfg(at=("aspp",), organ=False):
    c = {"model": {"backbone": "lunit_r50", "ssl_key": "BT", "weights_dir": "weights", "num_classes": 3,
                   "ctx_film": {"enabled": True, "at": list(at), "organ": organ, "hidden": 16}},
         "data": {"ctx": {"channels": [0, 1, 2]}}}
    return c


@pytest.mark.parametrize("at,organ", [(("aspp",), False), (("aspp", "decoder"), True)])
def test_ctx_film_zero_init_is_baseline(at, organ):
    torch.manual_seed(0)
    m = build_model(ctx_cfg(at, organ), pretrained=False).eval()
    base = build_model({"model": {k: v for k, v in ctx_cfg()["model"].items() if k != "ctx_film"}}, pretrained=False)
    base.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("ctx_film.")})
    base.eval()
    x = torch.randn(2, 3, 128, 128)
    ctx = torch.randn(2, 3, 32, 32)
    organ_ids = torch.tensor([0, -1]) if organ else None
    with torch.no_grad():
        assert torch.allclose(m(x, ctx=ctx, organ=organ_ids), base(x), atol=1e-6)
    with pytest.raises(ValueError):
        m(x)
    # trains: gradients reach the zero-init heads and the condition then changes the output
    m.train()
    m(x, ctx=ctx, organ=organ_ids).sum().backward()
    assert all(m.ctx_film.heads[s][-1].weight.grad.abs().sum() > 0 for s in at)
