"""A-2 ctx: tissue-context maps for the cell FoV, computed from a CA probability map of the whole tissue patch.

Every channel is computed on the full 1024² tissue map (so context outside the cell FoV counts), then the 256²
cell-FoV region (tissue px; = the 1024² cell image at 1/4 resolution) is cropped. Distances / blur widths are in µm
via the tissue mpp (≈ 0.778 µm/px).

channel  name        meaning                                                      theory (see reports/A2ctx_notes.md)
0        p_ca        CA probability                                               base
1        sdist       signed distance to the CA boundary, + inside / − outside,   tumor budding, EMT at the invasive
                     µm / 100, clipped to ±2.5                                     front, immune margin
2-4      dens25/100/250  p_ca Gaussian-blurred, σ = 25 / 100 / 250 µm             collective invasion, WPOI
5        frag_pa     local CA perimeter / area (σ 100 µm window), × 25 µm,       WPOI (pushing vs infiltrative)
                     clipped to [0, 4]; 0 where there is (almost) no CA
6        frag_cc     log(1 + number of CA connected components in a σ 100 µm     WPOI 4–5 (small islands, satellites)
                     Gaussian window)
"""
import numpy as np
from scipy import ndimage as ndi

from ocelot.data import labels as L

CHANNELS = ("p_ca", "sdist", "dens25", "dens100", "dens250", "frag_pa", "frag_cc")
FOV = 256          # cell FoV side in tissue px
SDIST_CLIP_UM = 250.0


def signed_distance_um(hard, mpp):
    """hard: bool CA mask -> signed distance (µm) to the CA/non-CA boundary, + inside, − outside, clipped."""
    if hard.all():
        return np.full(hard.shape, SDIST_CLIP_UM, np.float32)
    if not hard.any():
        return np.full(hard.shape, -SDIST_CLIP_UM, np.float32)
    d_in = ndi.distance_transform_edt(hard)     # CA px: distance to nearest non-CA px
    d_out = ndi.distance_transform_edt(~hard)   # non-CA px: distance to nearest CA px
    return np.clip((d_in - d_out) * mpp, -SDIST_CLIP_UM, SDIST_CLIP_UM).astype(np.float32)


def _blur(a, sigma_px, mode="reflect"):
    """Gaussian blur; wide kernels (σ > 16 px) run on a 4× downsampled map (block mean) and are upsampled back
    (bilinear) — the result is smooth on that scale anyway, and it is ~50× faster."""
    if sigma_px <= 16:
        return ndi.gaussian_filter(a, sigma_px, mode=mode)
    h, w = a.shape
    small = a.reshape(h // 4, 4, w // 4, 4).mean((1, 3))
    small = ndi.gaussian_filter(small, sigma_px / 4, mode=mode)
    return ndi.zoom(small, 4, order=1, mode="nearest", grid_mode=True)[:h, :w]


def context_maps(p_ca, mpp=0.778):
    """p_ca: float [H, W] in [0, 1] (whole tissue patch) -> float32 [7, H, W] (see CHANNELS)."""
    p = np.asarray(p_ca, np.float32)
    hard = p > 0.5
    out = [p, signed_distance_um(hard, mpp) / 100.0]
    for s_um in (25, 100, 250):
        out.append(_blur(p, s_um / mpp))
    s = 100 / mpp
    boundary = hard & ~ndi.binary_erosion(hard, border_value=1)   # the patch border is not a CA boundary
    area = _blur(hard.astype(np.float32), s)
    per = _blur(boundary.astype(np.float32), s)
    pa = np.where(area > 0.02, per / np.maximum(area, 1e-6) / mpp * 25.0, 0.0)   # px⁻¹ -> µm⁻¹, × 25 µm
    out.append(np.clip(pa, 0, 4))
    lab, n = ndi.label(hard, structure=np.ones((3, 3)))
    imp = np.zeros_like(p)
    if n:
        cy, cx = np.array(ndi.center_of_mass(hard, lab, range(1, n + 1))).T
        np.add.at(imp, (np.round(cy).astype(int), np.round(cx).astype(int)), 1.0)
    count = _blur(imp, s, "constant") * (2 * np.pi * s * s)  # expected count in the window
    out.append(np.log1p(np.maximum(count, 0)))
    return np.stack(out).astype(np.float32)


def fov_box(offset, size=1024, fov=FOV):
    """metadata patch_x/y_offset (relative center of the cell FoV) -> (x0, y0) of the fov² box, clipped."""
    x0 = int(round(offset[0] * size - fov / 2))
    y0 = int(round(offset[1] * size - fov / 2))
    return min(max(x0, 0), size - fov), min(max(y0, 0), size - fov)


def cell_fov_context(p_ca, offset, mpp=0.778):
    """Whole-patch CA prob + cell-FoV offset -> float16 [7, 256, 256] context of the cell FoV."""
    maps = context_maps(p_ca, mpp)
    x0, y0 = fov_box(offset, p_ca.shape[0])
    return maps[:, y0:y0 + FOV, x0:x0 + FOV].astype(np.float16)


def gt_ca_prob(mask_internal):
    """Internal tissue mask (0 BG, 1 CA, 255 ignore) -> CA 'probability' for the oracle context (ignore = 0.5)."""
    m = np.asarray(mask_internal)
    return np.where(m == L.IGNORE_INDEX, 0.5, (m == L.TISSUE_CA).astype(np.float32)).astype(np.float32)
