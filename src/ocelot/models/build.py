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
        ctx_film=_ctx_film_cfg(cfg),
    )


def _ctx_film_cfg(cfg):
    """model.ctx_film + in_channels from data.ctx.channels (the one place the context channels are listed)."""
    cf = dict(cfg["model"].get("ctx_film") or {})
    if cf.get("enabled"):
        cf["in_channels"] = len(cfg["data"]["ctx"]["channels"])
    return cf
