"""Losses. All support ignore_index (pixels excluded from both terms, Dice included)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ocelot.data.labels import IGNORE_INDEX


class FocalLoss(nn.Module):
    """Multi-class focal loss: mean over valid pixels of -alpha_t (1 - p_t)^gamma log p_t."""

    def __init__(self, gamma=2.0, alpha=None, ignore_index=IGNORE_INDEX):
        super().__init__()
        self.gamma, self.ignore_index = gamma, ignore_index
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32) if alpha is not None else None)

    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), 1)
        valid = target != self.ignore_index
        t = target.clamp(0, logits.shape[1] - 1)
        logp_t = logp.gather(1, t[:, None])[:, 0]
        loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
        if self.alpha is not None:
            loss = loss * self.alpha[t]
        return (loss * valid).sum() / valid.sum().clamp(min=1)


class DiceLoss(nn.Module):
    """Soft Dice averaged over classes (batch-pooled); ignored pixels masked out of pred and target."""

    def __init__(self, ignore_index=IGNORE_INDEX, include_background=True, smooth=1.0):
        super().__init__()
        self.ignore_index, self.include_bg, self.smooth = ignore_index, include_background, smooth

    def forward(self, logits, target):
        n = logits.shape[1]
        prob = F.softmax(logits.float(), 1)
        valid = (target != self.ignore_index)[:, None].float()
        onehot = F.one_hot(target.clamp(0, n - 1), n).permute(0, 3, 1, 2).float()
        prob, onehot = prob * valid, onehot * valid
        dims = (0, 2, 3)
        inter = (prob * onehot).sum(dims)
        denom = prob.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        if not self.include_bg:
            dice = dice[1:]
        return 1 - dice.mean()


class Combo(nn.Module):
    def __init__(self, terms):
        super().__init__()
        self.terms = nn.ModuleList([t for t, _ in terms])
        self.weights = [w for _, w in terms]

    def forward(self, logits, target):
        return sum(w * t(logits, target) for t, w in zip(self.terms, self.weights))


class SplitCellLoss(nn.Module):
    """Objectness focal loss plus TC/BC focal loss on foreground disk pixels only."""

    def __init__(self, gamma=2.0, tc_weight=1.0):
        super().__init__()
        self.gamma, self.tc_weight = gamma, tc_weight

    def forward(self, logits, target):
        obj_logits, cls_logits = logits[:, :1].float(), logits[:, 1:].float()
        positive = (target > 0).unsqueeze(1)
        obj_target = positive.float()
        obj_logp = F.logsigmoid(obj_logits * (2 * obj_target - 1))
        obj_loss = -((1 - obj_logp.exp()) ** self.gamma) * obj_logp
        obj_loss = obj_loss.mean()
        if not positive.any():
            return obj_loss
        # Internal labels: 1=TC, 2=BC; class head labels: 0=TC, 1=BC.
        cls_target = (target - 1).clamp(0, 1)
        logp = F.log_softmax(cls_logits, 1)
        logp_t = logp.gather(1, cls_target[:, None])[:, 0]
        cls_loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
        weights = torch.where(target == 1, self.tc_weight, 1.0).float()
        cls_loss = (cls_loss * weights * positive[:, 0]).sum() / positive.sum().clamp(min=1)
        return obj_loss + cls_loss


def build_loss(cfg_loss):
    name = cfg_loss["name"]
    if name == "split_cell":
        return SplitCellLoss(cfg_loss.get("gamma", 2.0), cfg_loss.get("tc_weight", 1.0))
    ign = cfg_loss.get("ignore_index", IGNORE_INDEX)
    if name == "focal":
        return FocalLoss(cfg_loss.get("gamma", 2.0), cfg_loss.get("alpha"), ign)
    if name == "focal_dice":
        return Combo([(FocalLoss(cfg_loss.get("gamma", 2.0), cfg_loss.get("alpha"), ign), 1.0),
                      (DiceLoss(ign, include_background=False), cfg_loss.get("dice_weight", 1.0))])
    if name == "ce_dice":
        return Combo([(nn.CrossEntropyLoss(ignore_index=ign), cfg_loss.get("ce_weight", 1.0)),
                      (DiceLoss(ign, include_background=True), cfg_loss.get("dice_weight", 1.0))])
    raise ValueError(name)
