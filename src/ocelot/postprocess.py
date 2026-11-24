"""Cell probability map -> points (OCELOT-style peak_local_max)."""
import numpy as np
from skimage.feature import peak_local_max

from ocelot.data.labels import CELL_BG


def cell_probs_to_points(prob, min_distance=5, threshold_abs=0.5, class_thresholds=None,
                         confidence_mode="class"):
    """prob: (3, H, W) probability-like map; channel 0 encodes no-cell, 1=TC, 2=BC.

    Foreground = 1 - p_bg; peaks of the foreground map above `threshold_abs` with `min_distance` spacing.
    Class of each peak = argmax over the cell classes; confidence = that class probability.
    Returns (N, 4) float array [x, y, internal_cls, conf].
    """
    prob = np.asarray(prob, dtype=np.float32)
    fg = 1.0 - prob[CELL_BG]
    peaks = peak_local_max(fg, min_distance=int(min_distance), threshold_abs=float(threshold_abs),
                           exclude_border=False)
    if len(peaks) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    y, x = peaks[:, 0], peaks[:, 1]
    cell = prob[1:, y, x]  # (C-1, N)
    cls = cell.argmax(0) + 1
    class_conf = cell.max(0)
    conf = fg[y, x] if confidence_mode == "objectness" else class_conf
    if class_thresholds:
        limits = np.asarray([class_thresholds.get("TC", 0.0), class_thresholds.get("BC", 0.0)], dtype=np.float32)
        keep = class_conf >= limits[cls - 1]
        x, y, cls, conf = x[keep], y[keep], cls[keep], conf[keep]
        if len(x) == 0:
            return np.zeros((0, 4), dtype=np.float32)
    return np.stack([x, y, cls, conf], 1).astype(np.float32)
