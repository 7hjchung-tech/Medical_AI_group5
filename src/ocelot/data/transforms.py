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


# ---------------------------------------------------------------- random scale (aug v2)
def sample_scale(rng, aug_cfg):
    """Zoom factor s (>1 = magnify): the crop reads a (crop / s)² region and resizes it to crop². 1.0 = off."""
    sc = aug_cfg.get("scale") or {}
    if rng.random() >= sc.get("p", 0.0):
        return 1.0
    lo, hi = sc.get("range", (1.0, 1.0))
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))  # log-uniform: symmetric zoom in / out


def scaled_crop_box(rng, size, crop, s):
    """Source box side for output `crop` at zoom `s` (clipped to the image)."""
    src = min(size, max(1, int(round(crop / s))))
    return random_crop_box(rng, size, src)


def resize_array(a, out, nearest):
    """(H, W[, C]) uint8 -> (out, out[, C]); nearest for label maps, bilinear (antialiased) for images."""
    from PIL import Image
    if a.shape[0] == out:
        return a
    return np.array(Image.fromarray(a).resize((out, out), Image.NEAREST if nearest else Image.BILINEAR))


def scale_points(pts, src, out):
    """Points in a src×src crop -> out×out (pixel-center convention)."""
    pts = np.array(pts, dtype=np.int64).reshape(-1, 3).copy()
    if src == out or len(pts) == 0:
        return pts
    f = out / src
    xy = np.floor((pts[:, :2] + 0.5) * f).astype(np.int64)
    pts[:, :2] = np.clip(xy, 0, out - 1)
    return pts


# ---------------------------------------------------------------- color / normalization
# skimage.color.rgb_from_hed (Ruifrok & Johnston); rows = H, E, DAB optical-density vectors
RGB_FROM_HED = torch.tensor([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
HED_FROM_RGB = torch.linalg.inv(RGB_FROM_HED)


def hed_jitter(x, alpha, beta):
    """Stain jitter (Tellez et al. 2018) on float [0, 1] RGB (3, H, W): optical density -> HED stains,
    s' = s * alpha + beta per stain channel, back to RGB. alpha = 1, beta = 0 is the identity (up to 1e-6 clipping).
    beta is in optical-density units."""
    od = -torch.log(x.clamp_min(1e-6))                       # (3, H, W)
    s = torch.einsum("chw,cd->dhw", od, HED_FROM_RGB)       # stains
    s = s * alpha.view(3, 1, 1) + beta.view(3, 1, 1)
    od2 = torch.einsum("dhw,dc->chw", s, RGB_FROM_HED)
    return torch.exp(-od2).clamp(0, 1)


class ColorAug:
    """Photometric aug on float tensors in [0, 1] (C, H, W): optional HED stain jitter (aug v2), color jitter,
    blur, noise."""

    def __init__(self, aug_cfg):
        # aug v2 HED stain jitter in optical-density space. Key `hed_od` (not `hed`): `aug.hed` is Stream B's
        # HED jitter (data/stain.py, uint8, sigma/bias), which is a separate implementation.
        hed = aug_cfg.get("hed_od") or {}
        self.hed_p, self.hed_a, self.hed_b = hed.get("p", 0.0), hed.get("alpha", 0.0), hed.get("beta", 0.0)
        cj = aug_cfg.get("color_jitter") or {}
        self.cj_p = cj.get("p", 0.0)
        self.cj = T.ColorJitter(cj.get("brightness", 0), cj.get("contrast", 0), cj.get("saturation", 0),
                                cj.get("hue", 0))
        bl = aug_cfg.get("blur") or {}
        self.blur_p, self.blur_sigma = bl.get("p", 0.0), tuple(bl.get("sigma", (0.1, 1.0)))
        nz = aug_cfg.get("noise") or {}
        self.noise_p, self.noise_std = nz.get("p", 0.0), nz.get("std", 0.0)

    def __call__(self, x, rng):
        if self.hed_p and rng.random() < self.hed_p:
            a = torch.from_numpy(rng.uniform(1 - self.hed_a, 1 + self.hed_a, 3)).float()
            b = torch.from_numpy(rng.uniform(-self.hed_b, self.hed_b, 3)).float()
            x = hed_jitter(x, a, b)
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
