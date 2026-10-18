import hashlib

import numpy as np
import pytest
import torch

from ocelot.data.labels import IGNORE_INDEX, points_to_disk_mask
from ocelot.losses import DiceLoss, FocalLoss, build_loss
from ocelot.metrics.cell_f1 import cell_f1
from ocelot.models.backbones import LunitResNet50, ViTSmall
from ocelot.models.build import build_model
from ocelot.postprocess import cell_probs_to_points
from ocelot.utils import resolve

DEV = "cuda" if torch.cuda.is_available() else "cpu"
HAS_BT = resolve("weights/bt_rn50_ep200.torch").exists()


def cfg(backbone="lunit_r50", num_classes=3, extra=0):
    return {"model": {"backbone": backbone, "ssl_key": "BT", "weights_dir": "weights", "num_classes": num_classes,
                      "extra_channels": extra}}


def checksum(module):
    h = hashlib.md5()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("shape", [(2, 3, 512, 512), (1, 3, 1024, 1024)])
def test_output_shape(shape):
    m = build_model(cfg(), pretrained=False).to(DEV).eval()
    with torch.no_grad():
        f = m.forward_features(torch.randn(shape, device=DEV))
    b, _, h, w = shape
    assert f["logits"].shape == (b, 3, h, w)
    assert f["low"].shape == (b, 256, h // 4, w // 4)
    assert f["high"].shape == (b, 2048, h // 16, w // 16)
    assert f["aspp"].shape == (b, 256, h // 16, w // 16)


def test_fusion_hook_extra_channels():
    m = build_model(cfg(extra=32), pretrained=False).to(DEV).eval()
    x = torch.randn(2, 3, 512, 512, device=DEV)
    extra = torch.randn(2, 32, 32, 32, device=DEV)  # = 512/16
    with torch.no_grad():
        f = m.forward_features(x, extra)
    assert f["fused"].shape == (2, 288, 32, 32) and f["logits"].shape == (2, 3, 512, 512)
    with pytest.raises(ValueError):
        m(x)  # missing extra
    m0 = build_model(cfg(), pretrained=False).to(DEV).eval()
    with pytest.raises(ValueError):
        m0(x, extra)  # hook disabled


def test_train_mode_batch1():
    m = build_model(cfg(), pretrained=False).to(DEV).train()
    m(torch.randn(1, 3, 256, 256, device=DEV)).sum().backward()


@pytest.mark.skipif(not HAS_BT, reason="Lunit BT weights not downloaded")
def test_lunit_weights_change_encoder():
    rand = LunitResNet50("BT", resolve("weights"), pretrained=False)
    lunit = LunitResNet50("BT", resolve("weights"), pretrained=True)
    imnet = build_model(cfg("imagenet_r50"), pretrained=True).encoder
    assert checksum(rand) != checksum(lunit) != checksum(imnet)
    sd = torch.load(resolve("weights/bt_rn50_ep200.torch"), map_location="cpu", weights_only=True)
    for k in ("conv1.weight", "layer4.2.conv3.weight", "layer1.0.bn1.running_mean"):
        assert torch.equal(lunit.net.state_dict()[k], sd[k])


def test_vit_placeholder():
    with pytest.raises(NotImplementedError):
        ViTSmall()


@pytest.mark.skipif(DEV != "cuda", reason="needs GPU")
@pytest.mark.parametrize("bs,size", [(1, 1024), (8, 512)])
def test_peak_memory(bs, size):
    m = build_model(cfg(), pretrained=False).cuda().train()
    opt = torch.optim.AdamW(m.parameters())
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(bs, 3, size, size, device="cuda")
    y = torch.randint(0, 3, (bs, size, size), device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        loss = torch.nn.functional.cross_entropy(m(x), y)
    loss.backward()
    opt.step()
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"\n[peak memory] fp16 AMP train step bs={bs} {size}x{size}: {peak:.2f} GiB")
    assert peak < torch.cuda.get_device_properties(0).total_memory / 2**30


# ------------------------------------------------------------------ losses
def test_losses_ignore_index():
    logits = torch.randn(2, 2, 16, 16)
    t = torch.randint(0, 2, (2, 16, 16))
    t2 = t.clone()
    t2[:, :4] = IGNORE_INDEX
    for loss in (FocalLoss(), DiceLoss(), build_loss({"name": "ce_dice"})):
        l1 = loss(logits, t2)
        logits2 = logits.clone()
        logits2[:, :, :4] = torch.randn(2, 2, 4, 16) * 10  # changing logits on ignored pixels: no effect
        assert torch.isfinite(l1) and torch.allclose(l1, loss(logits2, t2), atol=1e-6)


def test_losses_near_zero_on_perfect():
    t = torch.randint(0, 3, (1, 16, 16))
    logits = torch.nn.functional.one_hot(t, 3).permute(0, 3, 1, 2).float() * 30
    assert FocalLoss()(logits, t) < 1e-6
    assert build_loss({"name": "focal_dice"})(logits, t) < 1e-3


# ------------------------------------------------------------------ postprocess
def test_postprocess_recovers_gt_points():
    rng = np.random.default_rng(0)
    grid = np.stack(np.meshgrid(np.arange(20, 1000, 40), np.arange(20, 1000, 40)), -1).reshape(-1, 2)
    xy = grid[rng.choice(len(grid), 150, replace=False)]
    gt = np.concatenate([xy, rng.integers(1, 3, (150, 1))], 1)
    mask = points_to_disk_mask(gt, 1024, 1024, 7)
    onehot = np.eye(3, dtype=np.float32)[mask].transpose(2, 0, 1)
    # smooth so that disk centers are strict maxima (as a trained network's blob-like output)
    import scipy.ndimage as ndi
    prob = np.stack([ndi.gaussian_filter(c, 3) for c in onehot])
    prob /= prob.sum(0, keepdims=True)
    pts = cell_probs_to_points(prob, min_distance=5, threshold_abs=0.3)
    r = cell_f1([pts], [gt])
    assert r["mf1"] > 0.99, r
    assert cell_probs_to_points(np.eye(3)[np.zeros((64, 64), int)].transpose(2, 0, 1)).shape == (0, 4)
