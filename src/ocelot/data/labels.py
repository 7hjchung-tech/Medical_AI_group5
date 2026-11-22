"""Single source of truth for OCELOT class ids.

Raw file values (verified from data/.../metadata.json `label_info` and the files themselves, Step 3):
    cell CSV  : 1 = BC (background cell), 2 = TC (tumor cell)
    tissue PNG: 1 = BG, 2 = CA (cancer area), 255 = UNK
Internal (model) ids:
    cell  : 0 = background, 1 = TC, 2 = BC
    tissue: 0 = BG, 1 = CA, 255 = ignore (UNK)
"""
import numpy as np

# raw
RAW_CELL_BC, RAW_CELL_TC = 1, 2
RAW_TISSUE_BG, RAW_TISSUE_CA, RAW_TISSUE_UNK = 1, 2, 255

# internal
CELL_BG, CELL_TC, CELL_BC = 0, 1, 2
CELL_NAMES = {CELL_TC: "TC", CELL_BC: "BC"}
NUM_CELL_CLASSES = 3
TISSUE_BG, TISSUE_CA = 0, 1
TISSUE_NAMES = {TISSUE_BG: "BG", TISSUE_CA: "CA"}
NUM_TISSUE_CLASSES = 2
IGNORE_INDEX = 255

_CELL_RAW_TO_INTERNAL = {RAW_CELL_BC: CELL_BC, RAW_CELL_TC: CELL_TC}
_CELL_INTERNAL_TO_RAW = {v: k for k, v in _CELL_RAW_TO_INTERNAL.items()}


def cell_raw_to_internal(cls):
    cls = np.asarray(cls)
    out = np.full(cls.shape, -1, dtype=np.int64)
    for r, i in _CELL_RAW_TO_INTERNAL.items():
        out[cls == r] = i
    if (out < 0).any():
        raise ValueError(f"unknown raw cell classes: {np.unique(cls[out < 0])}")
    return out


def cell_internal_to_raw(cls):
    """For writing predictions in the official (raw) format: 1 = BC, 2 = TC."""
    cls = np.asarray(cls)
    out = np.full(cls.shape, -1, dtype=np.int64)
    for i, r in _CELL_INTERNAL_TO_RAW.items():
        out[cls == i] = r
    return out


def tissue_raw_to_internal(mask):
    mask = np.asarray(mask)
    out = np.full(mask.shape, IGNORE_INDEX, dtype=np.uint8)
    out[mask == RAW_TISSUE_BG] = TISSUE_BG
    out[mask == RAW_TISSUE_CA] = TISSUE_CA
    bad = ~np.isin(mask, [RAW_TISSUE_BG, RAW_TISSUE_CA, RAW_TISSUE_UNK])
    if bad.any():
        raise ValueError(f"unknown raw tissue values: {np.unique(mask[bad])}")
    return out


def points_to_disk_mask(points, height, width, radius):
    """Rasterize cell points into a seg map: each point -> filled disk {dx^2 + dy^2 <= r^2} of its class.

    points: (N, 3) int array of (x, y, internal_class). Disks are painted in row order, so where disks
    overlap the LATER point overwrites the earlier one (OCELOT-style; documented rule).
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    r = int(radius)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx ** 2 + yy ** 2) <= r * r
    for x, y, c in np.asarray(points, dtype=np.int64).reshape(-1, 3):
        x0, x1, y0, y1 = x - r, x + r + 1, y - r, y + r + 1
        cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, width), max(y0, 0), min(y1, height)
        if cx0 >= cx1 or cy0 >= cy1:
            continue
        d = disk[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        mask[cy0:cy1, cx0:cx1][d] = c
    return mask
