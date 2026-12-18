"""Detection-oriented evaluation: metrics, threshold sweeps, reporting."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def threshold_curve(y_true, y_score):
    """Return (thresholds, tp, fp) for ``predict = score >= threshold``.

    Starts with ``threshold=inf`` (predict nothing) so the sweep includes the
    all-negative operating point.
    """
    y = np.asarray(y_true).astype(np.int64).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    if len(s) == 0:
        return np.array([np.inf]), np.array([0]), np.array([0])
    last_of_group = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last_of_group]
    fp = np.cumsum(1 - y)[last_of_group]
    return np.r_[np.inf, s[last_of_group]], np.r_[0, tp], np.r_[0, fp]


def best_threshold(y_true, y_score, beta: float = 1.0, max_fpr: float | None = None) -> float:
    """Pick the threshold maximizing F-beta (beta=2 favors recall).

    ``max_fpr`` optionally caps the false-positive rate, which matters for
    alert-fatigue control in a real detector.
    """
    thresholds, tp, fp = threshold_curve(y_true, y_score)
    y = np.asarray(y_true).astype(np.int64)
    positives = max(int(y.sum()), 1)
    negatives = max(int(len(y) - y.sum()), 1)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives
    fbeta = (1 + beta ** 2) * precision * recall / np.maximum(
        beta ** 2 * precision + recall, 1e-12
    )
    fpr = fp / negatives
    valid = np.ones(len(thresholds), dtype=bool)
    if max_fpr is not None:
        valid &= fpr <= max_fpr
    if not valid.any():
        valid = np.ones(len(thresholds), dtype=bool)
    candidates = np.flatnonzero(valid)
    # Highest F-beta; ties resolve to the higher (more conservative) threshold.
    best = candidates[np.argmax(fbeta[candidates])]
    if not np.isfinite(thresholds[best]):
        return 0.5
    return float(thresholds[best])


def detection_metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    """Accuracy plus the metrics that matter for intrusion detection."""
    y = np.asarray(y_true).astype(np.int64).ravel()
    score = np.asarray(y_score, dtype=np.float64).ravel()
    pred = (score >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    beta = 2.0
    f2 = (1 + beta ** 2) * precision * recall / max(
        beta ** 2 * precision + recall, 1e-12
    )
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    try:
        auc = float(roc_auc_score(y, score))
    except ValueError:
        auc = float("nan")
    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / max(len(y), 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "fpr": fpr,
        "fnr": fnr,
        "roc_auc": auc,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": int(len(y)),
        "attacks": int(y.sum()),
    }


def format_metrics(metrics: dict, title: str | None = None) -> str:
    lines = []
    if title:
        lines.append(title)
    lines.append(
        f"  accuracy {metrics['accuracy']:.4f}  precision {metrics['precision']:.4f}"
        f"  recall {metrics['recall']:.4f}  f1 {metrics['f1']:.4f}"
        f"  f2 {metrics['f2']:.4f}  roc_auc {metrics['roc_auc']:.4f}"
    )
    lines.append(
        f"  threshold {metrics['threshold']:.4f}  FPR {metrics['fpr']:.4f}"
        f"  FNR {metrics['fnr']:.4f}  "
        f"TP {metrics['tp']}  FP {metrics['fp']}  FN {metrics['fn']}  TN {metrics['tn']}"
    )
    return "\n".join(lines)
