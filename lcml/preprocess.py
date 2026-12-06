"""Turn irregular light curves into padded tensors for the neural networks.

Per-observation (sequence) features
    t_scaled   time since first observation / survey baseline
    log_dt     log(1 + gap to previous observation), scaled
    dmag       magnitude minus median magnitude
    err        photometric uncertainty (x10)
    sin_phase, cos_phase
               phase at the best Lomb-Scargle period (physics-informed input)

Per-object (global) features
    Lomb-Scargle period, power and false-alarm probability plus simple
    variability statistics. These are standardised with training-set stats.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from .periodicity import best_period
from .simulate import SURVEY_DAYS, YEAR, LightCurve

MAX_LEN = 200
SEQ_FEATURES = ["t_scaled", "log_dt", "dmag", "err", "sin_phase", "cos_phase"]
GLOBAL_FEATURES = [
    "log10_period",
    "ls_power",
    "log10_fap",
    "amplitude",
    "std",
    "skew",
    "beyond_1std",
    "n_obs",
    "median_err",
]


@dataclass
class ArrayDataset:
    x: np.ndarray  # (N, L, F) sequence features
    mask: np.ndarray  # (N, L) True where an observation exists
    times: np.ndarray  # (N, L) days since first observation
    g: np.ndarray  # (N, G) global features
    y: np.ndarray  # (N,) class index, -1 for out-of-distribution classes
    labels: List[str]
    ls_period: np.ndarray  # (N,) best Lomb-Scargle period [days]
    true_period: np.ndarray
    true_t_peak: np.ndarray  # relative to first observation [days]

    def __len__(self) -> int:
        return len(self.y)


def featurize(lc: LightCurve, freqs: np.ndarray):
    n = min(lc.t.size, MAX_LEN)
    t, mag, err = lc.t[:n], lc.mag[:n], lc.err[:n]
    period, power, log_fap, _ = best_period(t, mag, freqs)

    phase = 2.0 * np.pi * np.mod(t / period, 1.0)
    t_rel = t - t[0]
    dt = np.diff(t, prepend=t[0])
    dmag = mag - np.median(mag)

    seq = np.zeros((MAX_LEN, len(SEQ_FEATURES)), dtype=np.float32)
    seq[:n] = np.column_stack(
        [t_rel / SURVEY_DAYS, np.log1p(dt) / np.log1p(YEAR), dmag, 10.0 * err, np.sin(phase), np.cos(phase)]
    )
    mask = np.zeros(MAX_LEN, dtype=bool)
    mask[:n] = True
    times = np.zeros(MAX_LEN, dtype=np.float32)
    times[:n] = t_rel

    std = mag.std()
    skew = float(np.mean(((mag - mag.mean()) / max(std, 1e-6)) ** 3))
    glob = np.array(
        [
            np.log10(period),
            power,
            max(log_fap, -50.0),
            np.percentile(mag, 95) - np.percentile(mag, 5),
            std,
            skew,
            np.mean(np.abs(mag - mag.mean()) > std),
            n / MAX_LEN,
            np.median(err),
        ],
        dtype=np.float32,
    )
    return seq, mask, times, glob, period, lc.t_peak - t[0]


def build_arrays(lcs: Sequence[LightCurve], classes: Sequence[str], freqs: np.ndarray) -> ArrayDataset:
    index = {c: i for i, c in enumerate(classes)}
    out = [featurize(lc, freqs) for lc in lcs]
    return ArrayDataset(
        x=np.stack([o[0] for o in out]),
        mask=np.stack([o[1] for o in out]),
        times=np.stack([o[2] for o in out]),
        g=np.stack([o[3] for o in out]),
        y=np.array([index.get(lc.label, -1) for lc in lcs], dtype=np.int64),
        labels=[lc.label for lc in lcs],
        ls_period=np.array([o[4] for o in out]),
        true_period=np.array([lc.period for lc in lcs]),
        true_t_peak=np.array([o[5] for o in out]),
    )


class GlobalScaler:
    """Standardise global features with statistics from the training set."""

    def fit(self, g: np.ndarray) -> "GlobalScaler":
        self.mean = g.mean(0)
        self.std = g.std(0) + 1e-6
        return self

    def transform(self, g: np.ndarray) -> np.ndarray:
        return ((g - self.mean) / self.std).astype(np.float32)
