"""DeepLabV3+ (explicit implementation) on a generic Backbone, with a Phase-2 fusion hook.

encoder -> high (stride 16) -> ASPP (256) -[concat extra (extra_channels)]-> upsample to stride 4
        -> concat with low (1x1 -> 48) -> 2x [3x3 conv 256 + BN + ReLU] -> 1x1 head -> upsample to input.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(cin, cout, k=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=(k // 2) * dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class ASPPPooling(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        # BN on a 1x1 map fails in train mode when B == 1 (one value per channel), so it is skipped there.
        self.conv = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        size = x.shape[-2:]
        y = self.conv(F.adaptive_avg_pool2d(x, 1))
        if not (self.training and y.shape[0] == 1):
            y = self.bn(y)
        y = self.relu(y)
        return F.interpolate(y, size=size, mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    def __init__(self, cin, cout=256, dilations=(6, 12, 18), dropout=0.1):
        super().__init__()
        self.branches = nn.ModuleList(
            [conv_bn_relu(cin, cout, 1)]
            + [conv_bn_relu(cin, cout, 3, d) for d in dilations]
            + [ASPPPooling(cin, cout)]
        )
        self.project = nn.Sequential(conv_bn_relu(cout * len(self.branches), cout, 1), nn.Dropout(dropout))

    def forward(self, x):
        return self.project(torch.cat([b(x) for b in self.branches], 1))


class Decoder(nn.Module):
    def __init__(self, low_channels, in_channels, low_proj=48, channels=256):
        super().__init__()
        self.low_proj = conv_bn_relu(low_channels, low_proj, 1)
        self.fuse = nn.Sequential(conv_bn_relu(in_channels + low_proj, channels, 3),
                                  conv_bn_relu(channels, channels, 3))

    def forward(self, x, low):
        x = F.interpolate(x, size=low.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, self.low_proj(low)], 1))


class DeepLabV3Plus(nn.Module):
    def __init__(self, backbone, num_classes, aspp_dilations=(6, 12, 18), aspp_dropout=0.1, extra_channels=0,
                 cell_head="softmax"):
        super().__init__()
        self.encoder = backbone
        self.aspp = ASPP(backbone.high_channels, 256, tuple(aspp_dilations), aspp_dropout)
        # Phase-2 fusion hook: features concatenated right after ASPP (e.g. 32ch tissue context -> 288ch)
        self.extra_channels = extra_channels
        self.decoder = Decoder(backbone.low_channels, 256 + extra_channels)
        self.cell_head = cell_head
        if cell_head == "split":
            # Channel 0 predicts cell presence; channels 1:3 classify TC vs BC.
            self.objectness_head = nn.Conv2d(256, 1, 1)
            self.class_head = nn.Conv2d(256, 2, 1)
        else:
            self.head = nn.Conv2d(256, num_classes, 1)

    def forward_features(self, x, extra=None):
        feats = self.encoder(x)
        aspp = self.aspp(feats["high"])
        fused = aspp
        if self.extra_channels:
            if extra is None or extra.shape[1] != self.extra_channels:
                raise ValueError(f"model expects extra features with {self.extra_channels} channels")
            if extra.shape[-2:] != aspp.shape[-2:]:
                extra = F.interpolate(extra, size=aspp.shape[-2:], mode="bilinear", align_corners=False)
            fused = torch.cat([aspp, extra], 1)
        elif extra is not None:
            raise ValueError("extra features given but extra_channels == 0")
        dec = self.decoder(fused, feats["low"])
        if self.cell_head == "split":
            logits = torch.cat([self.objectness_head(dec), self.class_head(dec)], 1)
        else:
            logits = self.head(dec)
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {"low": feats["low"], "high": feats["high"], "aspp": aspp, "fused": fused, "decoder": dec,
                "logits": logits}

    def forward(self, x, extra=None):
        return self.forward_features(x, extra)["logits"]
