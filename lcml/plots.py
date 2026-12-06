"""Figures for the README / report. All figures use one fixed class->colour map."""
from __future__ import annotations

from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from .simulate import LightCurve  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
CLASS_COLORS = {
    "constant": "#257de0",
    "rr_lyrae": "#f47230",
    "cepheid": "#00b894",
    "eclipsing_binary": "#f2a600",
    "supernova": "#ee7fac",
    "agn": "#008a17",
    "microlensing": "#6a4ce2",
}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
PRETTY = {
    "constant": "Constant",
    "rr_lyrae": "RR Lyrae",
    "cepheid": "Cepheid",
    "eclipsing_binary": "Eclipsing binary",
    "supernova": "Supernova",
    "agn": "AGN",
    "microlensing": "Microlensing (OOD)",
}

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
    }
)

SIM_NOTE = "Simulated survey light curves"


def _note(fig):
    fig.text(0.995, 0.005, SIM_NOTE, ha="right", va="bottom", fontsize=7, color=TEXT_2)


def plot_examples(examples: Dict[str, LightCurve], path: str) -> None:
    labels = list(examples)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2))
    for ax, label in zip(axes.flat, labels):
        lc = examples[label]
        ax.errorbar(lc.t, lc.mag, lc.err, fmt="o", ms=3, color=CLASS_COLORS[label], ecolor=GRID, elinewidth=0.8)
        ax.invert_yaxis()
        ax.set_title(PRETTY[label])
        ax.set_xlabel("Time [days]")
        ax.set_ylabel("Magnitude")
    ax = axes.flat[len(labels)]
    lc = examples["rr_lyrae"]
    phase = np.mod(lc.t / lc.period, 1.0)
    for shift in (0.0, 1.0):
        ax.errorbar(phase + shift, lc.mag, lc.err, fmt="o", ms=3, color=CLASS_COLORS["rr_lyrae"], ecolor=GRID, elinewidth=0.8)
    ax.invert_yaxis()
    ax.set_title(f"RR Lyrae folded (P = {lc.period:.3f} d)")
    ax.set_xlabel("Phase")
    ax.set_ylabel("Magnitude")
    for ax in axes.flat[len(labels) + 1:]:
        ax.axis("off")
    fig.tight_layout()
    _note(fig)
    fig.savefig(path)
    plt.close(fig)


def plot_training(histories: Dict[str, Dict[str, List[float]]], path: str) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for color, (name, h) in zip(SERIES, histories.items()):
        ep = np.arange(1, len(h["train_loss"]) + 1)
        a1.plot(ep, h["train_loss"], color=color, linestyle="--", label=f"{name} train")
        a1.plot(ep, h["val_loss"], color=color, label=f"{name} validation")
        a2.plot(ep, h["val_acc"], color=color, label=name)
    a1.set(title="Cross-entropy loss", xlabel="Epoch", ylabel="Loss")
    a2.set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    a1.legend()
    a2.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(cms: Dict[str, np.ndarray], classes: Sequence[str], path: str) -> None:
    fig, axes = plt.subplots(1, len(cms), figsize=(6.2 * len(cms), 5.4))
    axes = np.atleast_1d(axes)
    names = [PRETTY[c] for c in classes]
    for ax, (title, cm) in zip(axes, cms.items()):
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if norm[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(names, rotation=40, ha="right")
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(names)
        ax.set(title=title, xlabel="Predicted class", ylabel="True class")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_reliability(curves: Dict[str, tuple], path: str) -> None:
    """curves: name -> (ece, bin_conf, bin_acc, counts)."""
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle=":", label="Perfect calibration")
    for color, (name, (ece, conf, acc, counts)) in zip(SERIES, curves.items()):
        sel = counts > 0
        ax.plot(conf[sel], acc[sel], "o-", ms=5, color=color, label=f"{name} (ECE {ece:.3f})")
    ax.set(title="Reliability diagram (Transformer)", xlabel="Confidence", ylabel="Accuracy", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_selective(fracs: np.ndarray, accs: Dict[str, np.ndarray], path: str) -> None:
    """accs: '<model>: <score>' -> accuracy curve. Colour = model, line style = score."""
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    models = list(dict.fromkeys(k.split(":")[0] for k in accs))
    styles = {}
    for name, a in accs.items():
        model, score = (s.strip() for s in name.split(":", 1))
        ls = styles.setdefault(score, ["-", "--", ":"][len(styles)])
        ax.plot(100 * fracs, a, color=SERIES[models.index(model)], linestyle=ls, label=name)
    ax.set(title="Accuracy after rejecting uncertain objects", xlabel="Most uncertain objects rejected [%]", ylabel="Accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_ood(scores_in: Dict[str, np.ndarray], scores_out: Dict[str, np.ndarray], aurocs: Dict[str, float], best: str, path: str) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for color, name in zip(SERIES, scores_in):
        y = np.r_[np.zeros(len(scores_in[name])), np.ones(len(scores_out[name]))]
        s = np.r_[scores_in[name], scores_out[name]]
        fpr, tpr, _ = roc_curve(y, s)
        a1.plot(fpr, tpr, color=color, label=f"{name} (AUROC {aurocs[name]:.3f})")
    a1.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle=":")
    a1.set(title="Detecting unseen microlensing events", xlabel="False positive rate", ylabel="True positive rate")
    a1.legend(loc="lower right", fontsize=8)

    lo = np.log10(np.r_[scores_in[best], scores_out[best]] + 1e-6)
    bins = np.linspace(lo.min(), lo.max(), 50)
    a2.hist(np.log10(scores_in[best] + 1e-6), bins=bins, color=SERIES[0], alpha=0.75, label="Known classes", density=True)
    a2.hist(np.log10(scores_out[best] + 1e-6), bins=bins, color=CLASS_COLORS["microlensing"], alpha=0.75, label="Microlensing (unseen)", density=True)
    a2.set(title=f"{best} score distribution", xlabel="log10 anomaly score", ylabel="Density")
    a2.legend()
    fig.tight_layout()
    _note(fig)
    fig.savefig(path)
    plt.close(fig)


def plot_periods(examples: Dict[str, tuple], true_p: np.ndarray, found_p: np.ndarray, labels: Sequence[str], path: str) -> None:
    """examples: name -> (freqs, power, true_period)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    for color, (name, (freqs, power, p)) in zip(SERIES, examples.items()):
        ax.plot(1.0 / freqs, power, color=color, linewidth=1.0, label=f"{name} (true P = {p:.2f} d)")
    ax.set_xscale("log")
    ax.set(title="Lomb-Scargle periodograms", xlabel="Period [days]", ylabel="Normalised power")
    ax.legend(fontsize=8)

    ax = axes[1]
    grid = np.array([0.3, 60.0])
    ax.plot(grid, grid, color=TEXT_2, linewidth=1, linestyle=":")
    ax.plot(grid, grid / 2, color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(30, 33, "P", color=TEXT_2, fontsize=8)
    ax.text(30, 13, "P/2", color=TEXT_2, fontsize=8)
    for label in ["rr_lyrae", "cepheid", "eclipsing_binary"]:
        sel = np.array([lab == label for lab in labels])
        ax.scatter(true_p[sel], found_p[sel], s=10, color=CLASS_COLORS[label], label=PRETTY[label], alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(title="Recovered vs true period (test set)", xlabel="True period [days]", ylabel="Recovered period [days]")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    _note(fig)
    fig.savefig(path)
    plt.close(fig)


def plot_transients(examples: List[tuple], path: str) -> None:
    """examples: list of (LightCurve, score, estimated_peak)."""
    fig, axes = plt.subplots(1, len(examples), figsize=(5 * len(examples), 3.8))
    for ax, (lc, score, t_est) in zip(np.atleast_1d(axes), examples):
        ax.errorbar(lc.t, lc.mag, lc.err, fmt="o", ms=3, color=CLASS_COLORS[lc.label], ecolor=GRID, elinewidth=0.8)
        if np.isfinite(lc.t_peak):
            ax.axvline(lc.t_peak, color=TEXT_2, linestyle=":", linewidth=1.2, label="True peak")
        ax.axvline(t_est, color=TEXT, linestyle="--", linewidth=1.2, label="Detected peak")
        ax.invert_yaxis()
        ax.set(title=f"{PRETTY[lc.label]}  (score {score:.1f})", xlabel="Time [days]", ylabel="Magnitude")
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    _note(fig)
    fig.savefig(path)
    plt.close(fig)
