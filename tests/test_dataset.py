import numpy as np
import pytest
import torch

from ocelot.data import labels as L
from ocelot.data import transforms as TR
from ocelot.data.dataset import OcelotDataset, collate
from ocelot.utils import load_config, resolve

CFG = load_config(resolve("configs/base.yaml"))
HAS_DATA = (resolve(CFG["data"]["root"]) / "metadata.json").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="OCELOT data not downloaded")
ALL_GEOMS = [{"hflip": h, "vflip": v, "k": k} for h in (0, 1) for v in (0, 1) for k in range(4)]


def test_class_mapping():
    assert L.cell_raw_to_internal([1, 2]).tolist() == [L.CELL_BC, L.CELL_TC] == [2, 1]
    assert L.cell_internal_to_raw([1, 2]).tolist() == [2, 1]
    m = L.tissue_raw_to_internal(np.array([[1, 2, 255]], dtype=np.uint8))
    assert m.tolist() == [[0, 1, 255]]
    with pytest.raises(ValueError):
        L.cell_raw_to_internal([3])
    with pytest.raises(ValueError):
        L.tissue_raw_to_internal(np.array([0]))


@pytest.mark.parametrize("r", [3, 7])
def test_disk_radius(r):
    m = L.points_to_disk_mask([[50, 40, 1]], 100, 100, r)
    ys, xs = np.nonzero(m)
    assert xs.min() == 50 - r and xs.max() == 50 + r and ys.min() == 40 - r and ys.max() == 40 + r
    assert m[40, 50] == 1 and m[40 - r, 50 - r] == 0  # corner outside the disk
    d2 = (xs - 50) ** 2 + (ys - 40) ** 2
    assert (d2 <= r * r).all() and len(xs) == sum(1 for dx in range(-r, r + 1) for dy in range(-r, r + 1)
                                                  if dx * dx + dy * dy <= r * r)


def test_disk_overlap_later_wins_and_border():
    m = L.points_to_disk_mask([[10, 10, 1], [14, 10, 2]], 32, 32, 7)
    assert m[10, 12] == 2  # overlap -> later point (class 2)
    m = L.points_to_disk_mask([[0, 0, 1], [31, 31, 2]], 32, 32, 7)  # clipped at borders
    assert m[0, 0] == 1 and m[31, 31] == 2


@pytest.mark.parametrize("g", ALL_GEOMS)
def test_geom_points_follow_image(g):
    rng = np.random.default_rng(0)
    size = 64
    pts = np.stack([rng.integers(0, size, 20), rng.integers(0, size, 20), rng.integers(1, 3, 20)], 1)
    img = np.zeros((size, size), dtype=np.int64) - 1
    for n, (x, y, _) in enumerate(pts):
        img[y, x] = n  # unique marker per point (collisions irrelevant: check only the marker survives)
    img2 = TR.geom_array(img, g)
    pts2 = TR.geom_points(pts, size, g)
    for n, (x, y, _) in enumerate(pts2):
        if img[pts[n, 1], pts[n, 0]] == n:
            assert img2[y, x] == n
    # disk mask built after transform == transform of disk mask built before (point stays at disk center)
    m1 = TR.geom_array(L.points_to_disk_mask(pts[:1], size, size, 5), g)
    m2 = L.points_to_disk_mask(pts2[:1], size, size, 5)
    assert (m1 == m2).all()


@pytest.mark.parametrize("g", ALL_GEOMS)
def test_offset_transform(g):
    size, half = 1024, 128
    rng = np.random.default_rng(1)
    tissue = rng.integers(0, 255, (size, size), dtype=np.int64)
    off = np.array([0.375, 0.625])
    cx, cy = (off * size).round().astype(int)
    region = tissue[cy - half:cy + half, cx - half:cx + half]
    t2 = TR.geom_array(tissue, g)
    off2 = TR.geom_offset(off, g)
    cx2, cy2 = (off2 * size).round().astype(int)
    region2 = t2[cy2 - half:cy2 + half, cx2 - half:cx2 + half]
    assert (region2 == TR.geom_array(region, g)).all()


@needs_data
def test_test_split_locked():
    with pytest.raises(RuntimeError):
        OcelotDataset("test", "cell", CFG["data"])


@needs_data
def test_dataset_cell_tissue_shapes_and_labels():
    ds = OcelotDataset("val", "cell", CFG["data"])
    s = ds[0]
    assert s["cell_img"].shape == (3, 1024, 1024) and s["cell_mask"].shape == (1024, 1024)
    pts = s["cell_points"].numpy()
    assert set(np.unique(pts[:, 2])) <= {1, 2}
    assert (s["cell_mask"].numpy()[pts[:, 1], pts[:, 0]] > 0).all()
    t = OcelotDataset("val", "tissue", CFG["data"])[0]
    assert set(torch.unique(t["tissue_mask"]).tolist()) <= {0, 1, 255}


@needs_data
def test_augmented_points_at_disk_centers():
    torch.manual_seed(0)
    ds = OcelotDataset("train", "cell", CFG["data"], augment=True, ids=["001", "002", "003"])
    r = CFG["data"]["cell_disk_radius"]
    for _ in range(5):
        for s in (ds[0], ds[1], ds[2]):
            assert s["cell_img"].shape[-1] == CFG["data"]["crop_size"]
            pts = s["cell_points"].numpy()
            ref = L.points_to_disk_mask(pts, *s["cell_mask"].shape, r)
            assert (ref == s["cell_mask"].numpy()).all()


@needs_data
def test_pair_mode_alignment():
    """The tissue crop at the (transformed) offset, upsampled ×4, must look like the cell image."""
    cfg = dict(CFG["data"], aug=dict(CFG["data"]["aug"], color_jitter={"p": 0}, blur={"p": 0}, noise={"p": 0},
                                      hflip=0.5, vflip=0.5, rot90=0.5))
    torch.manual_seed(0)
    ds = OcelotDataset("train", "pair", cfg, augment=True, ids=["001", "123"])
    for _ in range(4):
        b = collate([ds[0], ds[1]])
        for n in range(2):
            ti, ci = b["tissue_img"][n:n + 1], b["cell_img"][n:n + 1]
            cx, cy = (b["offset"][n] * 1024).round().int().tolist()
            crop = ti[..., cy - 128:cy + 128, cx - 128:cx + 128]
            down = torch.nn.functional.avg_pool2d(ci, 4)  # cell 1024 -> 256 to match the tissue crop
            corr = torch.corrcoef(torch.stack([down.flatten(), crop.flatten()]))[0, 1]
            # measured: correct offset >= 0.96, flipped/swapped offset <= 0.31
            assert corr > 0.9, corr


# ------------------------------------------------------------------ aug v2 (A-1)
AUG_V2 = {"hed_od": {"p": 1.0, "alpha": 0.2, "beta": 0.05}, "scale": {"p": 1.0, "range": [0.8, 1.25]}}


def test_hed_jitter_identity_and_effect():
    x = torch.rand(3, 32, 32) * 0.9 + 0.05
    same = TR.hed_jitter(x, torch.ones(3), torch.zeros(3))
    assert torch.allclose(same, x, atol=1e-4)
    out = TR.hed_jitter(x, torch.tensor([1.1, 0.9, 1.0]), torch.tensor([0.02, -0.02, 0.0]))
    assert out.shape == x.shape and 0 <= out.min() and out.max() <= 1 and (out - x).abs().mean() > 1e-3


@pytest.mark.parametrize("s", [0.8, 1.25])
def test_scaled_crop_points_follow_image(s):
    """Bright dots at GT points must stay under the transformed points after crop + resize."""
    rng = np.random.default_rng(0)
    pts = np.concatenate([rng.integers(20, 1004, (60, 2)), np.ones((60, 1), int)], 1)
    img = np.zeros((1024, 1024), np.uint8)
    for x, y, _ in pts:
        img[y - 3:y + 4, x - 3:x + 4] = 255
    x0, y0, c = TR.scaled_crop_box(rng, 1024, 512, s)
    assert c == round(512 / s)
    p = TR.crop_points(pts, x0, y0, c)
    out = TR.resize_array(np.ascontiguousarray(img[y0:y0 + c, x0:x0 + c]), 512, False)
    q = TR.scale_points(p, c, 512)
    assert len(q) > 5 and (out[q[:, 1], q[:, 0]] > 128).all()


@needs_data
@pytest.mark.parametrize("task", ["cell", "tissue"])
def test_aug_v2_dataset(task):
    cfg = dict(CFG["data"], aug=dict(CFG["data"]["aug"], **AUG_V2))
    torch.manual_seed(0)
    ds = OcelotDataset("train", task, cfg, augment=True, ids=["001", "002", "003"])
    r = CFG["data"]["cell_disk_radius"]
    for _ in range(3):
        for k in range(3):
            smp = ds[k]
            assert smp[f"{task}_img"].shape == (3, 512, 512) and torch.isfinite(smp[f"{task}_img"]).all()
            if task == "cell":
                pts = smp["cell_points"].numpy()
                assert (L.points_to_disk_mask(pts, 512, 512, r) == smp["cell_mask"].numpy()).all()
            else:
                assert set(torch.unique(smp["tissue_mask"]).tolist()) <= {0, 1, 255}


@needs_data
def test_aug_v1_samples_unchanged_by_v2_code():
    """No scale/hed config -> identical samples for the same seed (v1 runs stay reproducible)."""
    cfg1 = CFG["data"]
    cfg_off = dict(cfg1, aug=dict(cfg1["aug"], hed_od={"p": 0.0}))  # hed_od present but off: must not draw from rng
    a = OcelotDataset("train", "cell", cfg1, augment=True, ids=["001"])
    b = OcelotDataset("train", "cell", cfg_off, augment=True, ids=["001"])
    torch.manual_seed(3)
    sa = a[0]
    torch.manual_seed(3)
    sb = b[0]
    assert torch.equal(sa["cell_img"], sb["cell_img"]) and torch.equal(sa["cell_points"], sb["cell_points"])
