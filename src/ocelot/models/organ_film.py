"""A-2: organ-conditioned FiLM on the cell model's ASPP output (channel-wise, one place).

    F' = F * (1 + eps * tanh(g + delta[organ])) + eps * (b + delta_b[organ])

* zero init  : g, b, delta, delta_b start at 0  ->  F' == F, the model starts identical to the baseline
* eps        : bounds the scale to [1 - eps, 1 + eps]
* L2 on delta: `l2_penalty()` is added to the loss (train.py), so organs with little data stay near the shared value
* unknown    : organ id -1 (organ dropout, or evaluation with --organ-mode unknown) uses the shared g, b only
* organs     : "all" or a list of organ names; organs not in the list use the shared values only (A2-4)
* shift_tanh : optionally bound the shift as well: eps * tanh(b + delta_b)

Organ ids come from batch["meta"][n]["organ"] (see organ_ids), so this works with any OcelotDataset that puts
the organ string in meta.
"""
import json

import numpy as np
import torch
import torch.nn as nn

ORGANS = ("bladder", "endometrium", "head-and-neck", "kidney", "prostate", "stomach")
UNKNOWN = -1


def organ_ids(metas, shuffle_map=None, device=None):
    """List of meta dicts -> LongTensor [B] of organ ids (-1 for anything not in ORGANS).

    shuffle_map: optional {sample id: organ} used instead of the true organ (control K2).
    """
    ids = []
    for m in metas:
        organ = shuffle_map.get(m["id"], m.get("organ")) if shuffle_map else m.get("organ")
        ids.append(ORGANS.index(organ) if organ in ORGANS else UNKNOWN)
    return torch.tensor(ids, dtype=torch.long, device=device)


def apply_organ_dropout(ids, p):
    """Replace each organ id by UNKNOWN with probability p (training only)."""
    if p <= 0:
        return ids
    drop = torch.rand(ids.shape, device=ids.device) < p
    return torch.where(drop, torch.full_like(ids, UNKNOWN), ids)


def shuffled_organ_map(root, seed):
    """Fixed random permutation of organ labels over all train + val samples (test excluded).

    Keeps how many samples each organ label has, but breaks the link between image and organ.
    The same seed gives the same map in training and evaluation.
    """
    pairs = json.loads((root / "metadata.json").read_text())["sample_pairs"]
    sids = sorted(k for k, v in pairs.items() if v.get("subset") in ("train", "val"))
    organs = [pairs[k]["organ"] for k in sids]
    perm = np.random.default_rng(seed).permutation(len(sids))
    return {sid: organs[j] for sid, j in zip(sids, perm)}


class OrganFiLM(nn.Module):
    def __init__(self, channels=256, eps=0.1, organs="all", shift_tanh=False):
        super().__init__()
        n = len(ORGANS)
        self.eps = float(eps)
        self.shift_tanh = bool(shift_tanh)
        self.g = nn.Parameter(torch.zeros(channels))
        self.b = nn.Parameter(torch.zeros(channels))
        self.delta_g = nn.Parameter(torch.zeros(n, channels))
        self.delta_b = nn.Parameter(torch.zeros(n, channels))
        if organs in (None, "all"):
            active = torch.ones(n, dtype=torch.bool)
        else:
            unknown = [o for o in organs if o not in ORGANS]
            if unknown:
                raise ValueError(f"unknown organs {unknown}; expected names from {ORGANS}")
            active = torch.tensor([o in organs for o in ORGANS], dtype=torch.bool)
        self.register_buffer("active", active, persistent=False)

    def _row_mask(self, organ):
        known = organ >= 0
        return (known & self.active[organ.clamp(min=0)]).unsqueeze(1)  # [B, 1]

    def scale_shift(self, organ):
        """organ: LongTensor [B] -> scale, shift: [B, C]."""
        idx = organ.clamp(min=0)
        use = self._row_mask(organ).to(self.g.dtype)
        dg = self.delta_g[idx] * use
        db = self.delta_b[idx] * use
        scale = 1.0 + self.eps * torch.tanh(self.g + dg)
        raw_shift = self.b + db
        shift = self.eps * (torch.tanh(raw_shift) if self.shift_tanh else raw_shift)
        return scale, shift

    def forward(self, f, organ):
        if organ.shape[0] != f.shape[0]:
            raise ValueError(f"organ ids for {organ.shape[0]} images, features for {f.shape[0]}")
        scale, shift = self.scale_shift(organ.to(f.device))
        return f * scale[:, :, None, None].to(f.dtype) + shift[:, :, None, None].to(f.dtype)

    def l2_penalty(self):
        """MEAN of squared organ deltas over active organs (scale-free: lambda * mean(delta^2) in the loss)."""
        a = self.active.to(self.delta_g.dtype).unsqueeze(1)
        n = (a.sum() * self.delta_g.shape[1] * 2).clamp(min=1)
        return (((self.delta_g * a) ** 2).sum() + ((self.delta_b * a) ** 2).sum()) / n
