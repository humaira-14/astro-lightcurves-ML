"""Anomaly / out-of-distribution detection on learned representations.

The classifiers are trained on known classes only. Objects from a class never
seen in training (microlensing events) should receive high anomaly scores.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


def mahalanobis_score(train_emb: np.ndarray, train_y: np.ndarray, test_emb: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Minimum class-conditional Mahalanobis distance with a shared covariance
    (Lee et al. 2018). Larger = more anomalous."""
    classes = np.unique(train_y)
    means = np.stack([train_emb[train_y == c].mean(0) for c in classes])
    centred = train_emb - means[np.searchsorted(classes, train_y)]
    cov = centred.T @ centred / len(train_emb)
    cov += ridge * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    precision = np.linalg.inv(cov)
    dists = []
    for mu in means:
        d = test_emb - mu
        dists.append(np.einsum("ij,jk,ik->i", d, precision, d))
    return np.min(np.stack(dists, axis=1), axis=1)


def isolation_forest_score(train_emb: np.ndarray, test_emb: np.ndarray, seed: int = 0) -> np.ndarray:
    """Isolation Forest fitted on training embeddings. Larger = more anomalous."""
    forest = IsolationForest(n_estimators=300, random_state=seed).fit(train_emb)
    return -forest.score_samples(test_emb)


def max_softmax_score(probs: np.ndarray) -> np.ndarray:
    """Baseline (Hendrycks & Gimpel 2017): 1 - max class probability."""
    return 1.0 - probs.max(1)
