"""Backbone interface + ResNet-50 encoders (Lunit SSL / ImageNet) + ViT-S placeholder.

Every backbone returns {"low": stride-4 features, "high": stride-16 features} and exposes
`low_channels` / `high_channels` so the decoder can be built for any encoder.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torchvision

LUNIT_FILES = {  # lunit-io/benchmark-ssl-pathology README
    "BT": "bt_rn50_ep200.torch",
    "MoCoV2": "mocov2_rn50_ep200.torch",
    "SwAV": "swav_rn50_ep200.torch",
}


class Backbone(nn.Module):
    low_channels: int  # stride 4
    high_channels: int  # stride 16

    def forward(self, x) -> dict:
        raise NotImplementedError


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
    """Placeholder for Phase 3.

    TODO(Phase 3): Lunit DINO ViT-S (p16 / p8). Take tokens from blocks 4/6/8/12, reshape to maps and build a
    multi-scale neck with transposed convs (stride 4 'low' and stride 16 'high'); interpolate positional
    embeddings for 512/1024 inputs.
    """

    low_channels = 384
    high_channels = 384

    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError("ViT-S backbone is planned for Phase 3")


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
        return ViTSmall()
    raise ValueError(name)
