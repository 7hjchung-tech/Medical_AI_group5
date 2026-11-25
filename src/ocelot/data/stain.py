"""Stream B: H&E stain augmentation and normalization (numpy, uint8 RGB HWC in -> uint8 RGB HWC out).

  * HEDJitter    Tellez et al. 2018/2019: in HED space each stain s_i -> s_i * a_i + b_i,
                 a_i ~ U(1 - sigma, 1 + sigma), b_i ~ U(-bias, bias). config: data.aug.hed
  * RandStainNA  Shen et al. 2022 (LAB branch only): per-image LAB mean/std are re-targeted (Reinhard) to values
                 sampled from N(train mean, train std * std_scale) of the per-image statistics.
                 Statistics come from scripts/stain_stats.py (TRAIN images only). config: data.aug.randstainna
  * Macenko      Macenko et al. 2009 normalization to one reference image. Applied offline to every split by
                 scripts/stain_normalize.py (same transform for train/val/test); training then reads the
                 normalized copies via data.image_root.

The HED conversion uses the Ruifrok & Johnston matrix exactly like skimage.color.rgb2hed / hed2rgb.
"""
import numpy as np

# ---------------------------------------------------------------- HED (Ruifrok & Johnston, as in skimage)
RGB_FROM_HED = np.array([[0.65, 0.70, 0.29],
                         [0.07, 0.99, 0.11],
                         [0.27, 0.57, 0.78]])
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED)
_LOG_ADJUST = np.log(1e-6)


def rgb_to_hed(img):
    """uint8 (H, W, 3) or float in [0, 1] -> float (H, W, 3) stain concentrations (H, E, D), >= 0."""
    rgb = _to_float(img)
    rgb = np.maximum(rgb, 1e-6)
    stains = (np.log(rgb) / _LOG_ADJUST) @ HED_FROM_RGB
    return np.maximum(stains, 0)


def hed_to_rgb(hed):
    """float (H, W, 3) HED -> float RGB in [0, 1]."""
    log_rgb = -(hed * -_LOG_ADJUST) @ RGB_FROM_HED
    return np.clip(np.exp(log_rgb), 0, 1)


def _to_float(img):
    img = np.asarray(img)
    return img.astype(np.float64) / 255.0 if img.dtype == np.uint8 else img.astype(np.float64)


def _to_uint8(x):
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


class HEDJitter:
    def __init__(self, p=0.0, sigma=0.05, bias=0.01, channels=(0, 1, 2)):
        self.p, self.sigma, self.bias, self.channels = float(p), float(sigma), float(bias), tuple(channels)

    def __call__(self, img, rng):
        if self.p <= 0 or rng.random() >= self.p:
            return img
        hed = rgb_to_hed(img)
        for c in self.channels:
            a = rng.uniform(1 - self.sigma, 1 + self.sigma)
            b = rng.uniform(-self.bias, self.bias)
            hed[..., c] = hed[..., c] * a + b
        return _to_uint8(hed_to_rgb(np.maximum(hed, 0)))


# ---------------------------------------------------------------- LAB statistics / RandStainNA
def lab_stats(img):
    """Per-image LAB channel mean and std over all pixels -> (mean[3], std[3])."""
    from skimage.color import rgb2lab
    lab = rgb2lab(_to_float(img)).reshape(-1, 3)
    return lab.mean(0), lab.std(0)


class RandStainNA:
    """stats: {"mean_mean": [3], "mean_std": [3], "std_mean": [3], "std_std": [3]} for one image kind (cell/tissue)."""

    def __init__(self, stats, p=0.0, std_scale=1.0):
        self.p, self.std_scale = float(p), float(std_scale)
        self.s = {k: np.asarray(v, dtype=np.float64) for k, v in stats.items()}

    def sample_target(self, rng):
        mu = rng.normal(self.s["mean_mean"], self.s["mean_std"] * self.std_scale)
        sd = rng.normal(self.s["std_mean"], self.s["std_std"] * self.std_scale)
        return mu, np.maximum(sd, 1e-3)

    def __call__(self, img, rng):
        if self.p <= 0 or rng.random() >= self.p:
            return img
        from skimage.color import lab2rgb, rgb2lab
        lab = rgb2lab(_to_float(img))
        flat = lab.reshape(-1, 3)
        mu_i, sd_i = flat.mean(0), np.maximum(flat.std(0), 1e-6)
        mu_t, sd_t = self.sample_target(rng)
        lab = (lab - mu_i) / sd_i * sd_t + mu_t
        lab[..., 0] = np.clip(lab[..., 0], 0, 100)
        return _to_uint8(lab2rgb(lab))


# ---------------------------------------------------------------- Macenko normalization
class Macenko:
    """fit(reference) once, then transform(img). Pixels with optical density < beta (white background) are not
    used to estimate the stain vectors; images with too few tissue pixels are returned unchanged."""

    def __init__(self, io=240, alpha=1.0, beta=0.15, min_tissue_px=500):
        self.io, self.alpha, self.beta, self.min_tissue_px = io, alpha, beta, min_tissue_px
        self.he_ref = None
        self.max_c_ref = None

    def _od(self, img):
        x = np.asarray(img, dtype=np.float64).reshape(-1, 3)
        return -np.log((x + 1) / self.io)

    def stain_matrix(self, img):
        """-> (he [3, 2] columns H, E; od [N, 3]) or (None, od) if not enough tissue."""
        od = self._od(img)
        tissue = od[np.all(od >= self.beta, axis=1)]
        if len(tissue) < self.min_tissue_px:
            return None, od
        _, vecs = np.linalg.eigh(np.cov(tissue.T))
        vecs = vecs[:, [1, 2]]                       # two largest eigenvectors
        vecs[:, vecs.sum(0) < 0] *= -1                # fix sign (OD is positive)
        proj = tissue @ vecs
        phi = np.arctan2(proj[:, 1], proj[:, 0])
        lo, hi = np.percentile(phi, self.alpha), np.percentile(phi, 100 - self.alpha)
        v1 = vecs @ np.array([np.cos(lo), np.sin(lo)])
        v2 = vecs @ np.array([np.cos(hi), np.sin(hi)])
        he = np.stack([v1, v2], 1) if v1[0] > v2[0] else np.stack([v2, v1], 1)  # H has the larger red OD
        he /= np.linalg.norm(he, axis=0, keepdims=True)
        return he, od

    def _concentrations(self, he, od):
        c, *_ = np.linalg.lstsq(he, od.T, rcond=None)
        return c                                       # [2, N]

    def fit(self, ref):
        he, od = self.stain_matrix(ref)
        if he is None:
            raise ValueError("reference image has too little tissue for Macenko")
        c = self._concentrations(he, od)
        self.he_ref, self.max_c_ref = he, np.percentile(c, 99, axis=1)
        return self

    def transform(self, img):
        assert self.he_ref is not None, "call fit(reference) first"
        img = np.asarray(img)
        he, od = self.stain_matrix(img)
        if he is None:
            return img
        c = self._concentrations(he, od)
        max_c = np.maximum(np.percentile(c, 99, axis=1), 1e-6)
        c = c * (self.max_c_ref / max_c)[:, None]
        out = self.io * np.exp(-(self.he_ref @ c))
        return np.clip(out.T.reshape(img.shape), 0, 255).astype(np.uint8)

    def state(self):
        return {"he_ref": self.he_ref.tolist(), "max_c_ref": self.max_c_ref.tolist(), "io": self.io,
                "alpha": self.alpha, "beta": self.beta}


# ---------------------------------------------------------------- composed train-time augmentation
class StainAug:
    """Built from data.aug for ONE image kind ("cell" | "tissue"). Identity when nothing is enabled."""

    def __init__(self, aug_cfg, kind):
        h = aug_cfg.get("hed") or {}
        self.hed = HEDJitter(h.get("p", 0.0), h.get("sigma", 0.05), h.get("bias", 0.01)) if h.get("p", 0) else None
        r = aug_cfg.get("randstainna") or {}
        self.rsn = None
        if r.get("p", 0):
            stats = load_randstainna_stats(r["stats_file"])[kind]
            self.rsn = RandStainNA(stats, r["p"], r.get("std_scale", 1.0))

    @property
    def enabled(self):
        return self.hed is not None or self.rsn is not None

    def __call__(self, img, rng):
        if self.rsn is not None:
            img = self.rsn(img, rng)
        if self.hed is not None:
            img = self.hed(img, rng)
        return img


def load_randstainna_stats(path):
    import yaml

    from ocelot.utils import resolve
    return yaml.safe_load(resolve(path).read_text())
