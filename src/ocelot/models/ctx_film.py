"""A-2 ctx: spatial FiLM of the cell model from tissue-context maps (+ optional organ embedding).

    h      = ctx_net(ctx)                      ctx: [B, C_ctx, H/4, W/4] (src/ocelot/data/tissue_ctx.py channels)
    h      = h + organ_emb[organ]              optional; organ -1 = unknown (own embedding row)
    γ, β   = head_at(h)                        per location and feature channel, at stride 16 (ASPP) and/or 4 (decoder)
    F'     = F · (1 + tanh(γ)) + β             heads are zero-initialised -> F' == F: starts as the baseline

The difference from A-2 organ FiLM: the condition is SPATIAL (where in the tissue each location is: inside CA,
invasive front, just outside, far away) and comes from the tissue model's prediction, not a per-image label.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ocelot.models.organ_film import ORGANS, UNKNOWN, apply_organ_dropout, organ_ids

SITES = ("aspp", "decoder")


class CtxFiLM(nn.Module):
    def __init__(self, in_channels, feat_channels=256, hidden=64, sites=("aspp",), organ=False):
        super().__init__()
        bad = [s for s in sites if s not in SITES]
        if bad or not sites:
            raise ValueError(f"ctx_film.at must be a non-empty subset of {SITES}: {sites}")
        self.sites = tuple(sites)
        self.net = nn.Sequential(nn.Conv2d(in_channels, hidden, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU())
        self.organ_emb = nn.Embedding(len(ORGANS) + 1, hidden) if organ else None   # last row = unknown
        if self.organ_emb is not None:
            nn.init.normal_(self.organ_emb.weight, std=0.02)
        self.heads = nn.ModuleDict()
        for s in self.sites:
            h = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(), nn.Conv2d(hidden, 2 * feat_channels, 1))
            nn.init.zeros_(h[-1].weight)
            nn.init.zeros_(h[-1].bias)
            self.heads[s] = h

    def condition(self, ctx, organ=None):
        """-> {site: (gamma, beta)} at the ctx resolution (resized to the feature map in modulate)."""
        h = self.net(ctx)
        if self.organ_emb is not None:
            if organ is None:
                raise ValueError("ctx_film.organ is on: pass organ ids")
            idx = torch.where(organ < 0, torch.full_like(organ, len(ORGANS)), organ)
            h = h + self.organ_emb(idx)[:, :, None, None]
        return {s: self.heads[s](h).chunk(2, 1) for s in self.sites}

    @staticmethod
    def modulate(f, gb):
        g, b = gb
        if g.shape[-2:] != f.shape[-2:]:
            # area-average to stride 16 (or interpolate if the map is smaller)
            mode = "area" if g.shape[-1] > f.shape[-1] else "bilinear"
            kw = {} if mode == "area" else {"align_corners": False}
            g = F.interpolate(g, size=f.shape[-2:], mode=mode, **kw)
            b = F.interpolate(b, size=f.shape[-2:], mode=mode, **kw)
        return f * (1 + torch.tanh(g)).to(f.dtype) + b.to(f.dtype)


def model_kwargs(model, batch, device, train=False, cfg=None):
    """Extra forward() kwargs for a batch: {} unless the model has ctx FiLM."""
    film = getattr(model, "ctx_film", None)
    if film is None:
        return {}
    if "cell_ctx" not in batch:
        raise ValueError("model.ctx_film is enabled but the batch has no cell_ctx (set data.ctx.dir)")
    kw = {"ctx": batch["cell_ctx"].to(device, non_blocking=True)}
    if film.organ_emb is not None:
        o = organ_ids(batch["meta"], device=device)
        p = float(((cfg or {}).get("model", {}).get("ctx_film") or {}).get("organ_dropout", 0.0))
        kw["organ"] = apply_organ_dropout(o, p) if train else o
    return kw
