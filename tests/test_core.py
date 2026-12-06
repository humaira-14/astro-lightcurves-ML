"""Fast unit tests: run with `pytest -q`."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lcml.anomaly import mahalanobis_score  # noqa: E402
from lcml.models import LightCurveTransformer, TemporalCNN  # noqa: E402
from lcml.periodicity import best_period, frequency_grid, lomb_scargle, lomb_scargle_reference, period_match  # noqa: E402
from lcml.preprocess import GLOBAL_FEATURES, MAX_LEN, SEQ_FEATURES, build_arrays  # noqa: E402
from lcml.simulate import KNOWN_CLASSES, LightCurve, generate_dataset, simulate_light_curve  # noqa: E402
from lcml.transients import detect_transient  # noqa: E402
from lcml.uncertainty import calibration_curve, decompose_uncertainty  # noqa: E402


def test_simulation_shapes_and_sorting():
    for lc in generate_dataset(KNOWN_CLASSES, 3, seed=0):
        assert lc.t.shape == lc.mag.shape == lc.err.shape
        assert np.all(np.diff(lc.t) >= 0)
        assert np.all(lc.err > 0)


def test_fast_lomb_scargle_matches_scipy():
    rng = np.random.default_rng(1)
    lc = simulate_light_curve("rr_lyrae", rng)
    freqs = frequency_grid()
    np.testing.assert_allclose(lomb_scargle(lc.t, lc.mag, freqs), lomb_scargle_reference(lc.t, lc.mag, freqs), atol=1e-8)


def test_recovers_period_of_clean_sinusoid():
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(0, 1000, 150))
    mag = 17 + 0.3 * np.sin(2 * np.pi * t / 7.3)
    period, power, log_fap, _ = best_period(t, mag, frequency_grid())
    assert period_match(period, 7.3) == "exact"
    assert power > 0.9 and log_fap < -10


def test_transient_scores_above_constant():
    rng = np.random.default_rng(3)
    sn = [detect_transient(lc.t, lc.mag, lc.err)[0] for lc in (simulate_light_curve("supernova", rng) for _ in range(20))]
    const = [detect_transient(lc.t, lc.mag, lc.err)[0] for lc in (simulate_light_curve("constant", rng) for _ in range(20))]
    assert np.median(sn) > np.max(const)


def test_models_forward_and_padding_invariance():
    ds = build_arrays(generate_dataset(KNOWN_CLASSES, 1, seed=4), KNOWN_CLASSES, frequency_grid())
    x, m, t = (torch.from_numpy(a) for a in (ds.x, ds.mask, ds.times))
    g = torch.zeros(len(ds), len(GLOBAL_FEATURES))
    for model in (TemporalCNN(len(SEQ_FEATURES), len(GLOBAL_FEATURES), 6), LightCurveTransformer(len(SEQ_FEATURES), len(GLOBAL_FEATURES), 6)):
        model.eval()
        out = model(x, m, t, g)
        assert out.shape == (len(ds), 6)
        # values in padded positions must not change the prediction
        x2 = x.clone()
        x2[~m] = 99.0
        assert torch.allclose(out, model(x2, m, t, g), atol=1e-5)
    assert ds.x.shape[1] == MAX_LEN


def test_uncertainty_and_calibration():
    probs = np.full((5, 10, 3), 1 / 3)
    u = decompose_uncertainty(probs)
    np.testing.assert_allclose(u["total"], np.log(3))
    np.testing.assert_allclose(u["epistemic"], 0, atol=1e-9)
    onehot = np.eye(3)[[0, 1, 2, 0]]
    ece, *_ = calibration_curve(onehot, np.array([0, 1, 2, 0]))
    assert ece < 1e-9


def test_mahalanobis_flags_far_points():
    rng = np.random.default_rng(5)
    emb = rng.normal(size=(500, 4))
    y = rng.integers(0, 2, 500)
    s = mahalanobis_score(emb, y, np.array([[0, 0, 0, 0], [20, 20, 20, 20]], dtype=float))
    assert s[1] > 10 * s[0]
