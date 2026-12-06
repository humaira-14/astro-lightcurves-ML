"""Simulation of irregularly sampled, ground-based survey light curves.

Each light curve is drawn from a simple physical or phenomenological model and
then "observed" with a realistic survey cadence: nightly observing windows,
seasonal gaps, magnitude-dependent (heteroscedastic) photometric noise and a
small rate of outliers.

Classes
-------
Known (used for training):
    constant, rr_lyrae, cepheid, eclipsing_binary, supernova, agn
Out-of-distribution (never seen in training, used for anomaly detection):
    microlensing
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

KNOWN_CLASSES: List[str] = [
    "constant",
    "rr_lyrae",
    "cepheid",
    "eclipsing_binary",
    "supernova",
    "agn",
]
OOD_CLASSES: List[str] = ["microlensing"]
PERIODIC_CLASSES = {"rr_lyrae", "cepheid", "eclipsing_binary"}
TRANSIENT_CLASSES = {"supernova", "microlensing"}

SURVEY_DAYS = 1000.0  # total survey baseline
SEASON_DAYS = 220.0  # length of each yearly observing season
YEAR = 365.25
NIGHT_FRACTION = 0.33  # observable fraction of each night (in days)
MIN_OBS, MAX_OBS = 80, 200
OUTLIER_RATE = 0.005


@dataclass
class LightCurve:
    t: np.ndarray  # observation times [days]
    mag: np.ndarray  # observed magnitudes
    err: np.ndarray  # 1-sigma photometric uncertainties [mag]
    label: str
    period: float = float("nan")  # true period [days] (periodic classes)
    t_peak: float = float("nan")  # true time of peak brightness (transients)
    params: Dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Survey cadence and noise
# --------------------------------------------------------------------------- #
def sample_cadence(rng: np.random.Generator, n_min: int = MIN_OBS, n_max: int = MAX_OBS) -> np.ndarray:
    """Observation times with nightly windows and yearly seasonal gaps."""
    n = int(rng.integers(n_min, n_max + 1))
    season_offset = rng.uniform(0.0, YEAR)
    times = np.empty(0)
    while times.size < n:
        nights = rng.integers(0, int(SURVEY_DAYS), size=4 * n)
        nights = nights[((nights + season_offset) % YEAR) < SEASON_DAYS]
        times = np.concatenate([times, nights + rng.uniform(0.0, NIGHT_FRACTION, size=nights.size)])
    return np.sort(rng.choice(times, size=n, replace=False))


def photometric_error(rng: np.random.Generator, mag: np.ndarray) -> np.ndarray:
    """Magnitude-dependent uncertainty: ~0.01 mag when bright, ~0.05 mag at m=19."""
    sigma = 0.008 + 0.04 * 10.0 ** (0.4 * (mag - 19.0))
    return sigma * rng.uniform(0.8, 1.2, size=np.shape(mag))


def _flux_ratio_to_mag(m0: float, flux_ratio: np.ndarray) -> np.ndarray:
    return m0 - 2.5 * np.log10(flux_ratio)


# --------------------------------------------------------------------------- #
# Astrophysical models: each returns (true_mag, period, t_peak, params)
# --------------------------------------------------------------------------- #
ModelOut = Tuple[np.ndarray, float, float, Dict[str, float]]


def _sawtooth(phase: np.ndarray, rise: float) -> np.ndarray:
    """Asymmetric pulsation shape: 1 = minimum light, 0 = maximum light.

    Rapid brightening over a fraction `rise` of the cycle, slow decline after.
    """
    phase = np.mod(phase, 1.0)
    return np.where(phase < rise, 1.0 - phase / rise, (phase - rise) / (1.0 - rise))


def _constant(rng: np.random.Generator, t: np.ndarray, m0: float) -> ModelOut:
    return np.full_like(t, m0), float("nan"), float("nan"), {}


def _rr_lyrae(rng: np.random.Generator, t: np.ndarray, m0: float) -> ModelOut:
    period = rng.uniform(0.35, 0.9)
    amp = rng.uniform(0.3, 1.0)
    rise = rng.uniform(0.1, 0.2)
    phase = t / period + rng.uniform()
    mag = m0 + amp * (_sawtooth(phase, rise) - 0.5)
    return mag, period, float("nan"), {"amplitude": amp}


def _cepheid(rng: np.random.Generator, t: np.ndarray, m0: float) -> ModelOut:
    period = 10.0 ** rng.uniform(np.log10(3.0), np.log10(50.0))
    amp = rng.uniform(0.4, 1.2)
    rise = rng.uniform(0.25, 0.4)
    phase = t / period + rng.uniform()
    bump = 0.08 * amp * np.sin(4.0 * np.pi * phase + rng.uniform(0.0, 2.0 * np.pi))
    mag = m0 + amp * (_sawtooth(phase, rise) - 0.5) + bump
    return mag, period, float("nan"), {"amplitude": amp}


def _eclipsing_binary(rng: np.random.Generator, t: np.ndarray, m0: float) -> ModelOut:
    period = 10.0 ** rng.uniform(np.log10(0.4), np.log10(10.0))
    depth1 = rng.uniform(0.3, 1.0)
    depth2 = depth1 * rng.uniform(0.1, 0.8)
    width = rng.uniform(0.02, 0.07)  # eclipse width in phase
    phase = np.mod(t / period + rng.uniform(), 1.0)

    def eclipse(center: float) -> np.ndarray:
        d = np.abs(phase - center)
        d = np.minimum(d, 1.0 - d)
        return np.exp(-0.5 * (d / width) ** 2)

    ellipsoidal = 0.03 * rng.uniform() * np.cos(4.0 * np.pi * phase)
    mag = m0 + depth1 * eclipse(0.0) + depth2 * eclipse(0.5) + ellipsoidal
    return mag, period, float("nan"), {"depth": depth1}


def _supernova(rng: np.random.Generator, t: np.ndarray, m0: float) -> ModelOut:
    """Bazin et al. (2009) parametric SN light curve on top of a host baseline."""
    t0 = rng.choice(t) + rng.uniform(-20.0, 10.0)
    amp = rng.uniform(0.5, 15.0)  # peak flux relative to host
    tau_rise = rng.uniform(1.0, 5.0)
    tau_fall = rng.uniform(15.0, 40.0)

    def flux(tt: np.ndarray) -> np.ndarray:
        x = tt - t0
        return amp * np.exp(-x / tau_fall - np.logaddexp(0.0, -x / tau_rise))

    grid = np.linspace(t0 - 30.0, t0 + 60.0, 4000)
    t_peak = float(grid[np.argmax(flux(grid))])
    mag = _flux_ratio_to_mag(m0, 1.0 + flux(t))
    return mag, float("nan"), t_peak, {"amplitude": amp}


def _agn(rng: np.random.Generator, t: np.ndarray, m0: float) -> ModelOut:
    """Damped random walk (Ornstein-Uhlenbeck) sampled exactly at irregular times."""
    tau = 10.0 ** rng.uniform(np.log10(50.0), np.log10(500.0))
    sf_inf = rng.uniform(0.15, 0.5)
    sigma = sf_inf / np.sqrt(2.0)
    x = np.empty_like(t)
    x[0] = rng.normal(0.0, sigma)
    for i in range(1, t.size):
        a = np.exp(-(t[i] - t[i - 1]) / tau)
        x[i] = a * x[i - 1] + rng.normal(0.0, sigma * np.sqrt(1.0 - a * a))
    return m0 + x, float("nan"), float("nan"), {"tau": tau}


def _microlensing(rng: np.random.Generator, t: np.ndarray, m0: float) -> ModelOut:
    """Point-source point-lens (Paczynski 1986) magnification with blending."""
    t0 = rng.choice(t) + rng.uniform(-10.0, 10.0)
    t_e = rng.uniform(8.0, 60.0)
    u0 = rng.uniform(0.05, 0.7)
    f_source = rng.uniform(0.3, 1.0)
    u = np.sqrt(u0 ** 2 + ((t - t0) / t_e) ** 2)
    magnification = (u ** 2 + 2.0) / (u * np.sqrt(u ** 2 + 4.0))
    mag = _flux_ratio_to_mag(m0, f_source * magnification + 1.0 - f_source)
    return mag, float("nan"), float(t0), {"t_e": t_e, "u0": u0}


MODELS: Dict[str, Callable[[np.random.Generator, np.ndarray, float], ModelOut]] = {
    "constant": _constant,
    "rr_lyrae": _rr_lyrae,
    "cepheid": _cepheid,
    "eclipsing_binary": _eclipsing_binary,
    "supernova": _supernova,
    "agn": _agn,
    "microlensing": _microlensing,
}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def simulate_light_curve(label: str, rng: np.random.Generator) -> LightCurve:
    t = sample_cadence(rng)
    m0 = rng.uniform(15.5, 19.5)
    true_mag, period, t_peak, params = MODELS[label](rng, t, m0)
    err = photometric_error(rng, true_mag)
    mag = true_mag + rng.normal(0.0, err)
    outliers = rng.random(t.size) < OUTLIER_RATE
    n_out = int(outliers.sum())
    if n_out:
        mag[outliers] += rng.choice([-1.0, 1.0], size=n_out) * rng.uniform(0.2, 0.6, size=n_out)
    params = dict(params, m0=m0)
    return LightCurve(t=t, mag=mag, err=err, label=label, period=period, t_peak=t_peak, params=params)


def generate_dataset(classes: Sequence[str], n_per_class: int, seed: int) -> List[LightCurve]:
    """Balanced, shuffled list of simulated light curves."""
    rng = np.random.default_rng(seed)
    labels = [c for c in classes for _ in range(n_per_class)]
    rng.shuffle(labels)
    return [simulate_light_curve(label, rng) for label in labels]
