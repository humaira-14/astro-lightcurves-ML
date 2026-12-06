"""Bayesian uncertainty estimation and calibration.

* Monte Carlo dropout (Gal & Ghahramani 2016): dropout stays active at test
  time and T stochastic forward passes approximate the posterior predictive.
* Uncertainty decomposition: total predictive entropy = expected entropy
  (aleatoric) + mutual information (epistemic).
* Calibration: expected calibration error (ECE) and temperature scaling.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

EPS = 1e-12


@torch.no_grad()
def mc_dropout_probs(model: nn.Module, loader: DataLoader, n_samples: int = 30, seed: int = 0) -> np.ndarray:
    """Class probabilities from `n_samples` stochastic passes, shape (S, N, C).

    The models contain no batch-norm, so train mode only switches dropout on.
    """
    torch.manual_seed(seed)
    model.train()
    samples = []
    for _ in range(n_samples):
        probs = [torch.softmax(model(x, m, t, g), dim=1) for x, m, t, g, _ in loader]
        samples.append(torch.cat(probs).numpy())
    model.eval()
    return np.stack(samples)


def decompose_uncertainty(samples: np.ndarray) -> Dict[str, np.ndarray]:
    mean = samples.mean(0)
    total = -(mean * np.log(mean + EPS)).sum(1)
    aleatoric = -(samples * np.log(samples + EPS)).sum(2).mean(0)
    return {"mean_probs": mean, "total": total, "aleatoric": aleatoric, "epistemic": total - aleatoric}


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def calibration_curve(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return (ECE, bin confidence, bin accuracy, bin counts)."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    bin_conf, bin_acc, counts = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins)
    for b in range(n_bins):
        sel = idx == b
        counts[b] = sel.sum()
        if counts[b]:
            bin_conf[b] = conf[sel].mean()
            bin_acc[b] = correct[sel].mean()
    ece = float(np.sum(counts / len(y) * np.abs(bin_acc - bin_conf)))
    return ece, bin_conf, bin_acc, counts


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single temperature T minimising validation NLL (Guo et al. 2017)."""
    logits_t = torch.from_numpy(logits).float()
    y_t = torch.from_numpy(y)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(logits_t / log_t.exp(), y_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def negative_log_likelihood(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-likelihood of the true class (a proper scoring rule)."""
    return float(-np.mean(np.log(probs[np.arange(len(y)), y] + EPS)))


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score: mean squared error against the one-hot target."""
    onehot = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def selective_accuracy(probs: np.ndarray, y: np.ndarray, uncertainty: np.ndarray, reject_fracs: np.ndarray) -> np.ndarray:
    """Accuracy on the retained objects after rejecting the most uncertain ones."""
    order = np.argsort(uncertainty)  # most certain first
    correct = (probs.argmax(1) == y)[order]
    accs = []
    for f in reject_fracs:
        keep = max(1, int(round(len(y) * (1.0 - f))))
        accs.append(correct[:keep].mean())
    return np.array(accs)
