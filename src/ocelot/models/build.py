"""config -> model."""
from ocelot.models.backbones import build_backbone
from ocelot.models.deeplabv3plus import DeepLabV3Plus


def build_model(cfg, pretrained=True):
    m = cfg["model"]
    if m.get("arch", "deeplabv3plus") != "deeplabv3plus":
        raise ValueError(m["arch"])
    return DeepLabV3Plus(
        build_backbone(m, pretrained),
        num_classes=m["num_classes"],
        aspp_dilations=m.get("aspp_dilations", (6, 12, 18)),
        aspp_dropout=m.get("aspp_dropout", 0.1),
        extra_channels=m.get("extra_channels", 0),
        cell_head=m.get("cell_head", "softmax"),
    )
