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


# ------------------------------------------------------------------ ViT-S (A-1)
HAS_DINO = resolve("weights/dino_vit_small_patch16_ep200.torch").exists()


def vit_cfg(low=4, high=12, num_classes=2):
    c = cfg("vit_s", num_classes)
    c["model"].update(vit_patch=16, low_block=low, high_block=high)
    return c


@pytest.mark.parametrize("size", [512, 1024])
def test_vit_output_shape(size):
    m = build_model(vit_cfg(6, 12), pretrained=False).to(DEV).eval()
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
        f = m.forward_features(torch.randn(1, 3, size, size, device=DEV))
    assert f["low"].shape == (1, 256, size // 4, size // 4)
    assert f["high"].shape == (1, 384, size // 16, size // 16)
    assert f["aspp"].shape == (1, 256, size // 16, size // 16)
    assert f["logits"].shape == (1, 2, size, size)


def test_vit_blocks_and_pos_embed_224_matches_timm():
    """At the pretraining size (14x14 grid) the resampled pos-embed is the original one and block outputs equal
    timm's own forward."""
    vit = ViTSmall(pretrained=False, low_block=4, high_block=12).eval()
    torch.nn.init.normal_(vit.vit.pos_embed, std=0.02)
    x = torch.randn(2, 3, 224, 224)
    assert torch.equal(vit.pos_embed_for(14, 14), vit.vit.pos_embed)
    with torch.no_grad():
        ours = vit.forward_blocks(x, {4, 12})
        t = vit.vit._pos_embed(vit.vit.patch_embed(x))
        ref = {}
        for i, blk in enumerate(vit.vit.blocks, 1):
            t = blk(t)
            ref[i] = t[:, 1:].transpose(1, 2).reshape(2, 384, 14, 14)
    for i in (4, 12):
        assert torch.allclose(ours[i], ref[i], atol=1e-5)
    # other grids interpolate (and keep the cls entry)
    pe = vit.pos_embed_for(32, 32)
    assert pe.shape == (1, 1 + 32 * 32, 384) and torch.equal(pe[:, :1], vit.vit.pos_embed[:, :1])


def test_vit_neck_high_starts_as_identity():
    vit = ViTSmall(pretrained=False).eval()
    f = torch.randn(1, 384, 8, 8)
    assert torch.allclose(vit.neck_high(f), f, atol=1e-6)


def test_vit_trunk_excludes_neck_and_layer_ids():
    vit = ViTSmall(pretrained=False)
    trunk_ids = {id(p) for p in vit.trunk().parameters()}
    assert all(id(p) not in trunk_ids for p in vit.neck_low.parameters())
    assert {vit.layer_id(n) for n, _ in vit.trunk().named_parameters()} == set(range(14))


@pytest.mark.skipif(not HAS_DINO, reason="Lunit DINO weights not downloaded")
def test_dino_weights_change_encoder():
    rand = ViTSmall(pretrained=False)
    path = resolve("weights/dino_vit_small_patch16_ep200.torch")
    dino = ViTSmall(path, pretrained=True)
    assert checksum(rand.vit) != checksum(dino.vit)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("pos_embed", "blocks.11.mlp.fc2.weight", "patch_embed.proj.weight"):
        assert torch.equal(dino.vit.state_dict()[k], sd[k])


def test_freeze_and_param_groups():
    from ocelot.engine.train import build_param_groups, set_encoder_trainable, set_train_mode
    tc = {"lr": 1e-4, "encoder_lr_mult": 0.1}
    m = build_model(vit_cfg(), pretrained=False)
    g = build_param_groups(m, tc)
    assert len(g) == 2 and g[1]["base_lr"] == pytest.approx(1e-5)
    assert sum(p.numel() for x in g for p in x["params"]) == sum(p.numel() for p in m.parameters())
    gl = build_param_groups(m, tc, layer_decay=0.5)
    assert len(gl) == 1 + 14 and gl[-1]["base_lr"] == pytest.approx(1e-5) and gl[1]["base_lr"] == pytest.approx(1e-5 * 0.5 ** 13)
    set_encoder_trainable(m, False, False)
    set_train_mode(m, 1, False)
    assert not any(p.requires_grad for p in m.encoder.vit.parameters())
    assert all(p.requires_grad for p in m.encoder.neck_low.parameters())
    assert m.encoder.neck_low.training and not m.encoder.vit.training
    # R50: trunk == whole encoder (baseline behaviour unchanged)
    r = build_model(cfg(), pretrained=False)
    assert r.encoder.trunk() is r.encoder
    gr = build_param_groups(r, tc)
    assert {id(p) for p in gr[1]["params"]} == {id(p) for p in r.encoder.parameters()}


@pytest.mark.skipif(DEV != "cuda", reason="needs GPU")
@pytest.mark.parametrize("bs,size", [(1, 1024), (8, 512)])
def test_vit_peak_memory(bs, size):
    m = build_model(vit_cfg(4, 12), pretrained=False).cuda().train()
    opt = torch.optim.AdamW(m.parameters())
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(bs, 3, size, size, device="cuda")
    y = torch.randint(0, 2, (bs, size, size), device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        loss = torch.nn.functional.cross_entropy(m(x), y)
    loss.backward()
    opt.step()
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"\n[peak memory] ViT-S/16 fp16 AMP train step bs={bs} {size}x{size}: {peak:.2f} GiB")
    assert peak < torch.cuda.get_device_properties(0).total_memory / 2**30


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
