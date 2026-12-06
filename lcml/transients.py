"""Unsupervised transient-event detection.

A transient is a single, temporary brightening on top of a quiet baseline.
For every time window of fixed length we sum the (clipped) significance of
brightening relative to a robust baseline. Variability that is present all
the time (pulsators, AGN) inflates the robust scatter and is therefore
suppressed, while a one-off event stands out.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def detect_transient(
    t: np.ndarray,
    mag: np.ndarray,
    err: np.ndarray,
    window: float = 60.0,
    min_points: int = 3,
    z_clip: float = 5.0,
) -> Tuple[float, float]:
    """Return (detection score, estimated time of peak brightness)."""
    baseline = np.median(mag)
    mad = 1.4826 * np.median(np.abs(mag - baseline))
    sigma = np.sqrt(err ** 2 + mad ** 2)
    z = np.clip((baseline - mag) / sigma, -z_clip, z_clip)  # positive = brighter

    cumsum = np.concatenate([[0.0], np.cumsum(z)])
    start = np.arange(t.size)
    stop = np.searchsorted(t, t + window, side="right")
    n_in = stop - start
    valid = n_in >= min_points
    if not valid.any():
        return 0.0, float("nan")

    scores = np.full(t.size, -np.inf)
    scores[valid] = (cumsum[stop[valid]] - cumsum[start[valid]]) / np.sqrt(n_in[valid])
    best = int(np.argmax(scores))
    in_window = slice(start[best], stop[best])
    t_peak = float(t[in_window][np.argmin(mag[in_window])])
    return float(scores[best]), t_peak
