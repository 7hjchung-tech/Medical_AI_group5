"""Backbone interface + ResNet-50 encoders (Lunit SSL / ImageNet) + ViT-S placeholder.

Every backbone returns {"low": stride-4 features, "high": stride-16 features} and exposes
`low_channels` / `high_channels` so the decoder can be built for any encoder.
"""
import math
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from timm.layers import resample_abs_pos_embed

LUNIT_FILES = {  # lunit-io/benchmark-ssl-pathology README
    "BT": "bt_rn50_ep200.torch",
    "MoCoV2": "mocov2_rn50_ep200.torch",
    "SwAV": "swav_rn50_ep200.torch",
    "DINO_p16": "dino_vit_small_patch16_ep200.torch",
    "DINO_p8": "dino_vit_small_patch8_ep200.torch",
}


class Backbone(nn.Module):
    low_channels: int  # stride 4
    high_channels: int  # stride 16

    def forward(self, x) -> dict:
        raise NotImplementedError

    def trunk(self) -> nn.Module:
        """Pretrained part: frozen in stage 1 (and throughout with model.freeze_encoder), trained with
        lr × encoder_lr_mult. Parameters outside it (e.g. a ViT neck) use the decoder lr and always train."""
        return self


class _ResNet50OS16(Backbone):
    """torchvision ResNet-50 without fc, output stride 16 (layer4 stride 1, dilation 2)."""

    low_channels = 256
    high_channels = 2048

    def __init__(self, spatial_dropout=0.0):
        super().__init__()
        self.net = torchvision.models.resnet50(weights=None, replace_stride_with_dilation=[False, False, True])
        del self.net.fc
        # OCELOT paper applies dropout after ResNet blocks; optional, off for the baseline
        self.drop = nn.Dropout2d(spatial_dropout) if spatial_dropout > 0 else nn.Identity()

    def forward(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        low = self.drop(n.layer1(x))
        x = self.drop(n.layer2(low))
        x = self.drop(n.layer3(x))
        high = self.drop(n.layer4(x))
        return {"low": low, "high": high}

    def load_trunk_state_dict(self, sd, source):
        """Load encoder weights; anything missing besides fc is an error."""
        sd = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in sd.items()}
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        res = self.net.load_state_dict(sd, strict=False)
        print(f"[{source}] missing keys: {res.missing_keys}  unexpected keys: {res.unexpected_keys}")
        if res.missing_keys or res.unexpected_keys:
            raise RuntimeError(f"[{source}] weight keys do not match ResNet-50 trunk")
        return res


class LunitResNet50(_ResNet50OS16):
    def __init__(self, key="BT", weights_dir="weights", pretrained=True, spatial_dropout=0.0):
        super().__init__(spatial_dropout)
        self.key = key
        if pretrained:
            path = Path(weights_dir) / LUNIT_FILES[key]
            if not path.exists():
                raise FileNotFoundError(f"{path} missing — run: python scripts/download_weights.py --keys {key}")
            self.load_trunk_state_dict(torch.load(path, map_location="cpu", weights_only=True), f"Lunit {key}")


class ImageNetResNet50(_ResNet50OS16):
    def __init__(self, pretrained=True, spatial_dropout=0.0):
        super().__init__(spatial_dropout)
        if pretrained:
            w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
            self.load_trunk_state_dict(w.get_state_dict(progress=False), "ImageNet IMAGENET1K_V2")


class ViTSmall(Backbone):
    """Lunit DINO ViT-S (timm layout) + 2-scale neck (Lunit SSL paper App. B.5, reduced to 2 scales).

    Tokens of block `low_block` / `high_block` (1-indexed, raw block output, no final norm) are reshaped to
    maps at stride `patch_size` and turned into
      low  (stride 4):  ConvT(k2,s2) -> BN -> GELU -> ConvT(k2,s2), 256 ch   (for patch 16)
      high (stride 16): 1x1 conv, 384 ch, initialised to identity
    The absolute position embedding (pretrained 14x14 grid) is bicubically resampled to the input grid.
    `trunk()` is the pretrained ViT only: the neck is trained with the decoder lr and also in stage 1.
    """

    low_channels = 256
    high_channels = 384
    embed_dim = 384
    depth = 12

    def __init__(self, weights_path=None, patch_size=16, low_block=4, high_block=12, pretrained=True):
        super().__init__()
        from timm.models.vision_transformer import VisionTransformer
        if not (1 <= low_block <= self.depth and 1 <= high_block <= self.depth):
            raise ValueError(f"blocks must be in 1..{self.depth}: {low_block}, {high_block}")
        self.patch_size, self.low_block, self.high_block = patch_size, low_block, high_block
        self.vit = VisionTransformer(img_size=224, patch_size=patch_size, embed_dim=self.embed_dim, depth=self.depth,
                                     num_heads=6, mlp_ratio=4, qkv_bias=True, num_classes=0)
        d = self.embed_dim
        up_low = int(round(math.log2(patch_size / 4)))   # stride patch -> 4
        up_high = int(round(math.log2(patch_size / 16)))  # stride patch -> 16
        if up_high < 0:
            raise ValueError("patch_size < 16 is not supported for the 'high' map")
        layers, c = [], d
        for i in range(up_low):
            layers.append(nn.ConvTranspose2d(c, 256, 2, 2))
            c = 256
            if i < up_low - 1:
                layers += [nn.BatchNorm2d(256), nn.GELU()]
        self.neck_low = nn.Sequential(*layers) if layers else nn.Conv2d(d, 256, 1)
        high = [nn.ConvTranspose2d(d, d, 2, 2) for _ in range(up_high)]  # empty for patch 16
        proj = nn.Conv2d(d, d, 1)
        with torch.no_grad():
            proj.weight.copy_(torch.eye(d)[:, :, None, None])
            proj.bias.zero_()
        self.neck_high = nn.Sequential(*high, proj)
        if pretrained:
            path = Path(weights_path)
            if not path.exists():
                raise FileNotFoundError(f"{path} missing — run: python scripts/download_weights.py --keys DINO_p{patch_size}")
            sd = torch.load(path, map_location="cpu", weights_only=True)
            sd = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in sd.items()}
            sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
            res = self.vit.load_state_dict(sd, strict=False)
            print(f"[Lunit DINO ViT-S/{patch_size}] missing keys: {res.missing_keys}  "
                  f"unexpected keys: {res.unexpected_keys}")
            if res.missing_keys or res.unexpected_keys:
                raise RuntimeError("Lunit DINO weight keys do not match timm ViT-S")

    def trunk(self):
        return self.vit

    def layer_id(self, name):
        """For layer-wise lr decay: 0 = embeddings, i = block i (1..12), 13 = final norm. `name` is relative to vit."""
        if name.startswith(("cls_token", "pos_embed", "patch_embed")):
            return 0
        if name.startswith("blocks."):
            return int(name.split(".")[1]) + 1
        return self.depth + 1

    def pos_embed_for(self, gh, gw):
        return resample_abs_pos_embed(self.vit.pos_embed, (gh, gw), num_prefix_tokens=1)

    def forward_blocks(self, x, blocks):
        """{block (1-indexed): map [B, 384, H/p, W/p]} for the requested blocks (stops after the last one)."""
        b, _, h, w = x.shape
        p = self.patch_size
        if h % p or w % p:
            raise ValueError(f"input {h}x{w} not divisible by patch {p}")
        gh, gw = h // p, w // p
        v = self.vit
        t = v.patch_embed.proj(x).flatten(2).transpose(1, 2)  # avoids timm's fixed img_size check
        t = torch.cat([v.cls_token.expand(b, -1, -1), t], 1) + self.pos_embed_for(gh, gw)
        t = v.norm_pre(v.pos_drop(t))
        out = {}
        for i, blk in enumerate(v.blocks[:max(blocks)], 1):
            t = blk(t)
            if i in blocks:
                out[i] = t[:, 1:].transpose(1, 2).reshape(b, self.embed_dim, gh, gw)
        return out

    def forward(self, x):
        f = self.forward_blocks(x, {self.low_block, self.high_block})
        return {"low": self.neck_low(f[self.low_block]), "high": self.neck_high(f[self.high_block])}


def build_backbone(cfg_model, pretrained=True) -> Backbone:
    name = cfg_model["backbone"]
    sd = cfg_model.get("spatial_dropout", 0.0)
    if name == "lunit_r50":
        from ocelot.utils import resolve
        return LunitResNet50(cfg_model.get("ssl_key", "BT"), resolve(cfg_model.get("weights_dir", "weights")),
                             pretrained, sd)
    if name == "imagenet_r50":
        return ImageNetResNet50(pretrained, sd)
    if name == "vit_s":
        from ocelot.utils import resolve
        patch = cfg_model.get("vit_patch", 16)
        return ViTSmall(resolve(cfg_model.get("weights_dir", "weights")) / LUNIT_FILES[f"DINO_p{patch}"], patch,
                        cfg_model.get("low_block", 4), cfg_model.get("high_block", 12), pretrained)
    raise ValueError(name)
