"""Period finding with the Lomb-Scargle periodogram."""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import lombscargle

from .simulate import SURVEY_DAYS


def frequency_grid(
    f_min: float = 1.0 / 500.0,
    f_max: float = 3.0,
    oversample: int = 5,
    baseline: float = SURVEY_DAYS,
) -> np.ndarray:
    """Uniform frequency grid [1/day] with spacing 1 / (oversample * baseline)."""
    return np.arange(f_min, f_max, 1.0 / (oversample * baseline))


def lomb_scargle_reference(t: np.ndarray, mag: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Normalised Lomb-Scargle power using scipy (slow; used to test the fast version)."""
    y = mag - mag.mean()
    return lombscargle(t, y, 2.0 * np.pi * freqs, normalize=True)


def lomb_scargle(t: np.ndarray, mag: np.ndarray, freqs: np.ndarray, block: int = 512) -> np.ndarray:
    """Normalised Lomb-Scargle power (0..1) at uniformly spaced frequencies [1/day].

    Vectorised implementation of the classical periodogram (Lomb 1976;
    Scargle 1982). For a uniform grid, exp(i w_k t) for the next block of
    frequencies is the current block times exp(i * block * dw * t), so
    trigonometric functions are evaluated only once. ~20x faster than scipy.
    """
    t = t - t.min()
    y = mag - mag.mean()
    omega = 2.0 * np.pi * freqs
    d_omega = omega[1] - omega[0]
    n = t.size

    phasor = np.exp(1j * np.outer(omega[:block], t))  # (block, N)
    step = np.exp(1j * block * d_omega * t)
    z1 = np.empty(omega.size, dtype=complex)  # sum y exp(i w t)
    z2 = np.empty(omega.size, dtype=complex)  # sum exp(2 i w t)
    for start in range(0, omega.size, block):
        stop = min(start + block, omega.size)
        e = phasor[: stop - start]
        z1[start:stop] = e @ y
        z2[start:stop] = (e * e).sum(1)
        phasor = phasor * step

    two_tau = np.angle(z2)  # 2 w tau
    cos_t, sin_t = np.cos(0.5 * two_tau), np.sin(0.5 * two_tau)
    yc = z1.real * cos_t + z1.imag * sin_t
    ys = z1.imag * cos_t - z1.real * sin_t
    cc = 0.5 * (n + np.abs(z2))
    ss = n - cc
    power = 0.5 * (yc ** 2 / cc + ys ** 2 / np.maximum(ss, 1e-12))
    return power * 2.0 / np.dot(y, y)


def log10_false_alarm_probability(power: float, n_obs: int, freqs: np.ndarray, baseline: float) -> float:
    """Approximate false-alarm probability of the highest peak (log10).

    Uses the single-frequency tail (1 - z)^((N - 3) / 2) and an effective
    number of independent frequencies M ~ baseline * frequency span.
    Computed in log space so that very significant peaks do not underflow.
    """
    z = float(np.clip(power, 0.0, 1.0 - 1e-12))
    log_single = 0.5 * (n_obs - 3) * np.log1p(-z)
    m = max(baseline * (freqs[-1] - freqs[0]), 1.0)
    log_fap_small = np.log(m) + log_single  # valid when FAP << 1
    if log_fap_small < -5.0:
        return float(log_fap_small / np.log(10.0))
    fap = -np.expm1(m * np.log1p(-np.exp(log_single)))
    return float(np.log10(max(fap, 1e-300)))


def best_period(t: np.ndarray, mag: np.ndarray, freqs: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
    """Return (period, peak power, log10 FAP, full periodogram)."""
    power = lomb_scargle(t, mag, freqs)
    i = int(np.argmax(power))
    baseline = float(t.max() - t.min())
    log_fap = log10_false_alarm_probability(power[i], t.size, freqs, baseline)
    return 1.0 / freqs[i], float(power[i]), log_fap, power


def period_match(p_found: float, p_true: float, tol: float = 0.01) -> str:
    """Classify a recovered period as 'exact', 'half', 'double' or 'miss'."""
    for name, factor in (("exact", 1.0), ("half", 0.5), ("double", 2.0)):
        if abs(p_found / (factor * p_true) - 1.0) < tol:
            return name
    return "miss"
