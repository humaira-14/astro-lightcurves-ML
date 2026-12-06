"""End-to-end pipeline: simulate -> featurise -> train -> evaluate -> figures.

Usage
-----
    python run_pipeline.py            # full run (~25-30 min on a laptop CPU)
    python run_pipeline.py --quick    # smoke test (~1 min)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from lcml import anomaly, plots, uncertainty
from lcml.models import LightCurveTransformer, TemporalCNN, count_parameters
from lcml.periodicity import best_period, frequency_grid, period_match
from lcml.preprocess import GLOBAL_FEATURES, SEQ_FEATURES, GlobalScaler, build_arrays
from lcml.simulate import (
    KNOWN_CLASSES,
    OOD_CLASSES,
    PERIODIC_CLASSES,
    TRANSIENT_CLASSES,
    generate_dataset,
)
from lcml.train import make_loader, predict_embeddings, predict_logits, train_model
from lcml.transients import detect_transient


def log(msg: str) -> None:
    print(msg, flush=True)


def bootstrap_accuracy_ci(pred: np.ndarray, y: np.ndarray, seed: int, n_boot: int = 2000) -> list:
    """95 % bootstrap confidence interval of test accuracy (resampling test objects)."""
    rng = np.random.default_rng(seed)
    correct = (pred == y).astype(float)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    accs = correct[idx].mean(1)
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-per-class", type=int, default=1200, help="light curves per known class (all splits)")
    p.add_argument("--n-ood", type=int, default=500, help="unseen-class (microlensing) test light curves")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--mc-samples", type=int, default=30, help="Monte Carlo dropout passes")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="results")
    p.add_argument("--quick", action="store_true", help="tiny run to check everything works")
    p.add_argument("--resume", action="store_true", help="load trained weights from <out>/models instead of training")
    args = p.parse_args()
    if args.quick:
        args.n_per_class, args.n_ood, args.epochs, args.mc_samples = 120, 60, 2, 4
    return args


def main() -> None:
    args = parse_args()
    t_start = time.time()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    out = Path(args.out)
    fig_dir = out / "figures"
    model_dir = out / "models"
    fig_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict = {"config": vars(args)}
    classes = KNOWN_CLASSES

    # ------------------------------------------------------------------ data
    log("[1/7] Simulating light curves ...")
    n_train, n_val, n_test = (int(round(f * args.n_per_class)) for f in (0.7, 0.15, 0.15))
    train_lc = generate_dataset(classes, n_train, args.seed)
    val_lc = generate_dataset(classes, n_val, args.seed + 1)
    test_lc = generate_dataset(classes, n_test, args.seed + 2)
    ood_lc = generate_dataset(OOD_CLASSES, args.n_ood, args.seed + 3)
    log(f"      train {len(train_lc)}  val {len(val_lc)}  test {len(test_lc)}  unseen-class {len(ood_lc)}")
    metrics["dataset"] = {
        split: {c: sum(lc.label == c for lc in lcs) for c in classes + OOD_CLASSES if any(lc.label == c for lc in lcs)}
        for split, lcs in (("train", train_lc), ("val", val_lc), ("test", test_lc), ("test_unseen", ood_lc))
    }
    metrics["dataset"]["note"] = (
        "Each split is an independent simulation (different random seed); no light curve appears in more than one split. "
        "All splits come from the same simulator, so the test set has no distribution shift."
    )

    log("[2/7] Lomb-Scargle periodograms + features ...")
    freqs = frequency_grid()
    train, val, test, ood = (build_arrays(lcs, classes, freqs) for lcs in (train_lc, val_lc, test_lc, ood_lc))
    scaler = GlobalScaler().fit(train.g)
    g_train, g_val, g_test, g_ood = (scaler.transform(d.g) for d in (train, val, test, ood))
    train_loader = make_loader(train, g_train, shuffle=True)
    val_loader = make_loader(val, g_val)
    test_loader = make_loader(test, g_test)
    ood_loader = make_loader(ood, g_ood)

    examples = {c: next(lc for lc in test_lc + ood_lc if lc.label == c) for c in classes + OOD_CLASSES}
    plots.plot_examples(examples, str(fig_dir / "example_light_curves.png"))

    # ------------------------------------------------------- classification
    log("[3/7] Training classifiers ...")
    n_in, n_g, n_c = len(SEQ_FEATURES), len(GLOBAL_FEATURES), len(classes)
    models = {
        "Temporal CNN": TemporalCNN(n_in, n_g, n_c),
        "Transformer": LightCurveTransformer(n_in, n_g, n_c),
    }
    histories, cms, cls_metrics = {}, {}, {}

    rf = RandomForestClassifier(n_estimators=400, random_state=args.seed, n_jobs=-1).fit(train.g, train.y)
    rf_pred = rf.predict(test.g)
    cls_metrics["Random forest (global features only)"] = {
        "accuracy": accuracy_score(test.y, rf_pred),
        "accuracy_95ci": bootstrap_accuracy_ci(rf_pred, test.y, args.seed),
        "macro_f1": f1_score(test.y, rf_pred, average="macro"),
    }

    test_logits, val_logits = {}, {}
    for name, model in models.items():
        log(f"  {name}: {count_parameters(model):,} parameters")
        t0 = time.time()
        weights = model_dir / f"{name.lower().replace(' ', '_')}.pt"
        history_file = model_dir / f"{name.lower().replace(' ', '_')}_history.json"
        if args.resume and weights.exists():
            model.load_state_dict(torch.load(weights, weights_only=True))
            log(f"  {name}: loaded trained weights from {weights}")
            if history_file.exists():
                histories[name] = json.loads(history_file.read_text())
        else:
            histories[name] = train_model(model, train_loader, val_loader, epochs=args.epochs, log=log)
            torch.save(model.state_dict(), weights)
            history_file.write_text(json.dumps(histories[name]))
        test_logits[name] = predict_logits(model, test_loader)
        val_logits[name] = predict_logits(model, val_loader)
        pred = test_logits[name].argmax(1)
        cms[name] = confusion_matrix(test.y, pred, labels=range(n_c))
        cls_metrics[name] = {
            "accuracy": accuracy_score(test.y, pred),
            "accuracy_95ci": bootstrap_accuracy_ci(pred, test.y, args.seed),
            "macro_f1": f1_score(test.y, pred, average="macro"),
            "per_class_f1": dict(zip(classes, f1_score(test.y, pred, average=None).tolist())),
            "train_minutes": None if args.resume and weights.exists() else (time.time() - t0) / 60,
            "parameters": count_parameters(model),
        }
        log(f"  {name}: test accuracy {cls_metrics[name]['accuracy']:.4f}  macro-F1 {cls_metrics[name]['macro_f1']:.4f}")
    metrics["classification"] = cls_metrics
    if len(histories) == len(models):
        plots.plot_training(histories, str(fig_dir / "training_curves.png"))
    plots.plot_confusion(cms, classes, str(fig_dir / "confusion_matrices.png"))

    # ------------------------------------------------- Bayesian uncertainty
    log("[4/7] Monte Carlo dropout uncertainty + calibration ...")
    unc_metrics, mc = {}, {}
    reject = np.linspace(0.0, 0.5, 26)
    selective = {}
    for name, model in models.items():
        mc[name] = {
            "test": uncertainty.decompose_uncertainty(uncertainty.mc_dropout_probs(model, test_loader, args.mc_samples, args.seed)),
            "ood": uncertainty.decompose_uncertainty(uncertainty.mc_dropout_probs(model, ood_loader, args.mc_samples, args.seed)),
        }
        det_probs = uncertainty.softmax(test_logits[name])
        temp = uncertainty.fit_temperature(val_logits[name], val.y)
        variants = {
            "Deterministic": det_probs,
            "MC dropout": mc[name]["test"]["mean_probs"],
            f"Temperature scaled (T={temp:.2f})": uncertainty.softmax(test_logits[name] / temp),
        }
        curves = {k: uncertainty.calibration_curve(p, test.y) for k, p in variants.items()}
        # Proper scoring rules: does calibration make the probabilities more reliable?
        scoring = {
            k: {
                "accuracy": accuracy_score(test.y, p.argmax(1)),
                "ece": curves[k][0],
                "nll": uncertainty.negative_log_likelihood(p, test.y),
                "brier": uncertainty.brier_score(p, test.y),
            }
            for k, p in variants.items()
        }
        # Does the uncertainty point at the mistakes? (AUROC for flagging misclassified objects)
        det_wrong = det_probs.argmax(1) != test.y
        mc_wrong = mc[name]["test"]["mean_probs"].argmax(1) != test.y
        error_detection = {
            "1 - max softmax (deterministic)": roc_auc_score(det_wrong, 1.0 - det_probs.max(1)),
            "MC predictive entropy": roc_auc_score(mc_wrong, mc[name]["test"]["total"]),
            "MC mutual information": roc_auc_score(mc_wrong, mc[name]["test"]["epistemic"]),
        }
        sel_mc = uncertainty.selective_accuracy(mc[name]["test"]["mean_probs"], test.y, mc[name]["test"]["total"], reject)
        sel_det = uncertainty.selective_accuracy(det_probs, test.y, 1.0 - det_probs.max(1), reject)
        selective[f"{name}: MC dropout entropy"] = sel_mc
        selective[f"{name}: max softmax"] = sel_det
        at = lambda s, f: float(s[np.argmin(np.abs(reject - f))])  # noqa: E731
        unc_metrics[name] = {
            "temperature": temp,
            "scoring_rules": scoring,
            "misclassification_detection_auroc": error_detection,
            "n_errors_test": int(det_wrong.sum()),
            "selective_accuracy": {
                "mc_entropy": {"reject_0": at(sel_mc, 0.0), "reject_10pct": at(sel_mc, 0.1), "reject_20pct": at(sel_mc, 0.2)},
                "max_softmax": {"reject_0": at(sel_det, 0.0), "reject_10pct": at(sel_det, 0.1), "reject_20pct": at(sel_det, 0.2)},
            },
        }
        log(f"  {name}: scoring {json.dumps(scoring, default=float)}")
        log(f"  {name}: error-detection AUROC {json.dumps(error_detection)}")
        if name == "Transformer":
            plots.plot_reliability(curves, str(fig_dir / "reliability_diagram.png"))
        log(f"  {name}: ECE " + ", ".join(f"{k} {v[0]:.4f}" for k, v in curves.items()))
    metrics["uncertainty"] = unc_metrics
    plots.plot_selective(reject, selective, str(fig_dir / "selective_accuracy.png"))

    # ---------------------------------------------------- anomaly detection
    log("[5/7] Anomaly detection on an unseen class (microlensing) ...")
    ood_metrics = {}
    for name, model in models.items():
        emb_train = predict_embeddings(model, make_loader(train, g_train))
        emb_test = predict_embeddings(model, test_loader)
        emb_ood = predict_embeddings(model, ood_loader)
        s_in = {
            "Max softmax": anomaly.max_softmax_score(mc[name]["test"]["mean_probs"]),
            "MC predictive entropy": mc[name]["test"]["total"],
            "MC mutual information": mc[name]["test"]["epistemic"],
            "Mahalanobis (embedding)": anomaly.mahalanobis_score(emb_train, train.y, emb_test),
            "Isolation Forest (embedding)": anomaly.isolation_forest_score(emb_train, emb_test, args.seed),
        }
        s_out = {
            "Max softmax": anomaly.max_softmax_score(mc[name]["ood"]["mean_probs"]),
            "MC predictive entropy": mc[name]["ood"]["total"],
            "MC mutual information": mc[name]["ood"]["epistemic"],
            "Mahalanobis (embedding)": anomaly.mahalanobis_score(emb_train, train.y, emb_ood),
            "Isolation Forest (embedding)": anomaly.isolation_forest_score(emb_train, emb_ood, args.seed),
        }
        aurocs = {
            k: roc_auc_score(np.r_[np.zeros(len(s_in[k])), np.ones(len(s_out[k]))], np.r_[s_in[k], s_out[k]])
            for k in s_in
        }
        ood_metrics[name] = aurocs
        log(f"  {name}: AUROC " + ", ".join(f"{k} {v:.3f}" for k, v in aurocs.items()))
        if name == "Transformer":
            keys = ["Max softmax", "MC mutual information", "Mahalanobis (embedding)", "Isolation Forest (embedding)"]
            best = max(keys, key=lambda k: aurocs[k])
            plots.plot_ood({k: s_in[k] for k in keys}, {k: s_out[k] for k in keys}, aurocs, best, str(fig_dir / "anomaly_detection.png"))
    metrics["anomaly_detection_auroc"] = ood_metrics

    # ------------------------------------------------------------ periods
    log("[6/7] Period recovery ...")
    period_metrics = {}
    periodic = np.array([lab in PERIODIC_CLASSES for lab in test.labels])
    for label in sorted(PERIODIC_CLASSES):
        sel = np.array([lab == label for lab in test.labels])
        matches = [period_match(f, p) for f, p in zip(test.ls_period[sel], test.true_period[sel])]
        period_metrics[label] = {k: matches.count(k) / len(matches) for k in ("exact", "half", "double", "miss")}
    log_fap = test.g[:, GLOBAL_FEATURES.index("log10_fap")]
    period_metrics["periodic_vs_nonperiodic_auroc_from_fap"] = roc_auc_score(periodic, -log_fap)
    metrics["period_recovery"] = period_metrics
    log("  " + json.dumps(period_metrics))

    pgram_examples = {}
    for label in ["rr_lyrae", "cepheid", "eclipsing_binary"]:
        lc = examples[label]
        _, _, _, power = best_period(lc.t, lc.mag, freqs)
        pgram_examples[plots.PRETTY[label]] = (freqs, power, lc.period)
    plots.plot_periods(pgram_examples, test.true_period[periodic], test.ls_period[periodic],
                       [lab for lab, p in zip(test.labels, periodic) if p], str(fig_dir / "period_recovery.png"))

    # --------------------------------------------------------- transients
    log("[7/7] Transient detection ...")
    val_scores = np.array([detect_transient(lc.t, lc.mag, lc.err)[0] for lc in val_lc])
    val_neg = np.array([lc.label not in TRANSIENT_CLASSES for lc in val_lc])
    threshold = float(np.quantile(val_scores[val_neg], 0.95))  # 5% false-positive rate on validation

    all_lc = test_lc + ood_lc
    det = [detect_transient(lc.t, lc.mag, lc.err) for lc in all_lc]
    scores = np.array([d[0] for d in det])
    is_tr = np.array([lc.label in TRANSIENT_CLASSES for lc in all_lc])
    flagged = scores > threshold
    peak_err = np.array([abs(d[1] - lc.t_peak) for d, lc in zip(det, all_lc) if lc.label in TRANSIENT_CLASSES])
    recall_by_class = {
        c: float(flagged[[lc.label == c for lc in all_lc]].mean()) for c in classes + OOD_CLASSES
    }
    metrics["transient_detection"] = {
        "auroc": roc_auc_score(is_tr, scores),
        "threshold": threshold,
        "flag_rate_by_class": recall_by_class,
        "false_positive_rate_test": float(flagged[~is_tr].mean()),
        "median_peak_time_error_days": float(np.median(peak_err[flagged[is_tr]])) if flagged[is_tr].any() else None,
    }
    log("  " + json.dumps(metrics["transient_detection"]))
    tr_examples = []
    for label in ["supernova", "microlensing", "rr_lyrae"]:
        i = next(i for i, lc in enumerate(all_lc) if lc.label == label and (label == "rr_lyrae" or flagged[i]))
        tr_examples.append((all_lc[i], scores[i], det[i][1]))
    plots.plot_transients(tr_examples, str(fig_dir / "transient_detection.png"))

    metrics["runtime_minutes"] = (time.time() - t_start) / 60
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    log(f"Done in {metrics['runtime_minutes']:.1f} min. Results in {out.resolve()}")


if __name__ == "__main__":
    main()
