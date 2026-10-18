"""Tissue segmentation IoU with UNK (ignore_index) pixels excluded from numerator and denominator.

Dataset-level: confusion matrix accumulated over all images -> IoU_BG, IoU_CA, mIoU (mean of the two).
Auxiliary: per-image mIoU averaged over images (classes absent in both GT and pred of an image are skipped).
"""
import numpy as np
import torch

from ocelot.data.labels import IGNORE_INDEX, NUM_TISSUE_CLASSES, TISSUE_NAMES


class TissueIoU:
    def __init__(self, num_classes=NUM_TISSUE_CLASSES, ignore_index=IGNORE_INDEX):
        self.n, self.ignore = num_classes, ignore_index
        self.reset()

    def reset(self):
        self.cm = np.zeros((self.n, self.n), dtype=np.int64)
        self.per_image = []

    def _cm(self, pred, gt):
        pred, gt = torch.as_tensor(pred).flatten().long(), torch.as_tensor(gt).flatten().long()
        valid = gt != self.ignore
        idx = gt[valid] * self.n + pred[valid].clamp(0, self.n - 1)
        return torch.bincount(idx, minlength=self.n * self.n).reshape(self.n, self.n).cpu().numpy()

    @staticmethod
    def _iou(cm):
        inter = np.diag(cm).astype(np.float64)
        union = cm.sum(0) + cm.sum(1) - np.diag(cm)
        return np.where(union > 0, inter / np.maximum(union, 1), np.nan)

    def update(self, pred, gt):
        """pred, gt: (H, W) or (B, H, W) label maps (gt may contain ignore_index)."""
        pred, gt = torch.as_tensor(pred), torch.as_tensor(gt)
        if pred.ndim == 2:
            pred, gt = pred[None], gt[None]
        for p, g in zip(pred, gt):
            cm = self._cm(p, g)
            self.cm += cm
            iou = self._iou(cm)
            if not np.all(np.isnan(iou)):
                self.per_image.append(np.nanmean(iou))

    def compute(self):
        iou = self._iou(self.cm)
        res = {f"iou_{TISSUE_NAMES[c].lower()}": float(iou[c]) for c in range(self.n)}
        res["miou"] = float(np.nanmean(iou))
        res["miou_per_image"] = float(np.mean(self.per_image)) if self.per_image else float("nan")
        return res
