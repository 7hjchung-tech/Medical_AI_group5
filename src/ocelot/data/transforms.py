"""Augmentations operating jointly on images, masks, cell points and the cell-FoV offset.

Geometry convention: points are pixel indices (x = column, y = row). A transform maps pixel (x, y) of a
W×W image exactly as numpy does for the image array, so a point stays at the center of its disk.
The offset (cx, cy) is the relative center of the cell FoV in the tissue patch, in [0, 1].
"""
import numpy as np
import torch
import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as TF


# ---------------------------------------------------------------- geometry
def sample_geom(rng, aug_cfg):
    return {
        "hflip": rng.random() < aug_cfg.get("hflip", 0.0),
        "vflip": rng.random() < aug_cfg.get("vflip", 0.0),
        "k": int(rng.integers(1, 4)) if rng.random() < aug_cfg.get("rot90", 0.0) else 0,
    }


def geom_array(a, g):
    """a: (H, W[, C]) numpy array."""
    if g["hflip"]:
        a = a[:, ::-1]
    if g["vflip"]:
        a = a[::-1]
    if g["k"]:
        a = np.rot90(a, g["k"], axes=(0, 1))
    return np.ascontiguousarray(a)


def geom_points(pts, size, g):
    """pts: (N, 3) [x, y, cls] on a square `size`×`size` image."""
    pts = np.array(pts, dtype=np.int64).reshape(-1, 3)
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    if g["hflip"]:
        x = size - 1 - x
    if g["vflip"]:
        y = size - 1 - y
    for _ in range(g["k"]):  # np.rot90 (counter-clockwise): (x, y) -> (y, size-1-x)
        x, y = y, size - 1 - x
    pts[:, 0], pts[:, 1] = x, y
    return pts


def geom_offset(off, g):
    """Relative center (cx, cy) of a region; same mapping as geom_points in continuous coords."""
    cx, cy = float(off[0]), float(off[1])
    if g["hflip"]:
        cx = 1.0 - cx
    if g["vflip"]:
        cy = 1.0 - cy
    for _ in range(g["k"]):
        cx, cy = cy, 1.0 - cx
    return np.array([cx, cy], dtype=np.float32)


def random_crop_box(rng, size, crop):
    if crop is None or crop >= size:
        return 0, 0, size
    return int(rng.integers(0, size - crop + 1)), int(rng.integers(0, size - crop + 1)), crop


def crop_points(pts, x0, y0, c):
    pts = np.array(pts, dtype=np.int64).reshape(-1, 3).copy()
    pts[:, 0] -= x0
    pts[:, 1] -= y0
    keep = (pts[:, 0] >= 0) & (pts[:, 0] < c) & (pts[:, 1] >= 0) & (pts[:, 1] < c)
    return pts[keep]


# ---------------------------------------------------------------- color / normalization
class ColorAug:
    """Weak photometric aug on float tensors in [0, 1] (C, H, W)."""

    def __init__(self, aug_cfg):
        cj = aug_cfg.get("color_jitter") or {}
        self.cj_p = cj.get("p", 0.0)
        self.cj = T.ColorJitter(cj.get("brightness", 0), cj.get("contrast", 0), cj.get("saturation", 0),
                                cj.get("hue", 0))
        bl = aug_cfg.get("blur") or {}
        self.blur_p, self.blur_sigma = bl.get("p", 0.0), tuple(bl.get("sigma", (0.1, 1.0)))
        nz = aug_cfg.get("noise") or {}
        self.noise_p, self.noise_std = nz.get("p", 0.0), nz.get("std", 0.0)

    def __call__(self, x, rng):
        if rng.random() < self.cj_p:
            x = self.cj(x)
        if rng.random() < self.blur_p:
            s = float(rng.uniform(*self.blur_sigma))
            x = TF.gaussian_blur(x, kernel_size=2 * int(round(3 * s)) + 1, sigma=s)
        if rng.random() < self.noise_p:
            x = x + torch.randn_like(x) * self.noise_std
        return x.clamp(0, 1)


def to_tensor(img):
    """uint8 HWC numpy -> float CHW tensor in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)


def normalize(x, mean, std):
    return (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)


def denormalize(x, mean, std):
    return x * torch.tensor(std).view(3, 1, 1) + torch.tensor(mean).view(3, 1, 1)
