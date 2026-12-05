"""Explicit positive labels, ranking metrics and masked forecast metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, auc, roc_auc_score


def ranking_metrics(labels: np.ndarray, scores: np.ndarray, k: int = 100) -> dict:
    labels = np.asarray(labels, dtype=bool).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if len(labels) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Ranking scores must be finite and match the label shape")
    positives = int(labels.sum())
    if positives == 0 or positives == len(labels):
        raise ValueError("Detection requires both positive and negative candidates")
    precision, recall, _ = precision_recall_curve(labels, scores)
    # Break exact ties independently of labels; equal scores imply no ordering.
    tie_rng = np.random.default_rng(8675309)
    order = np.lexsort((tie_rng.random(len(scores)), -scores))
    effective_k = min(k, len(labels))
    return {
        "candidates": len(labels), "positives": positives,
        "prevalence": float(labels.mean()),
        "auprc_ap": float(average_precision_score(labels, scores)),
        "auprc_trapezoid": float(auc(recall, precision)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "k": effective_k, "precision_at_k": float(labels[order[:effective_k]].mean()),
    }


def forecast_metrics(prediction: np.ndarray, target: np.ndarray) -> dict:
    valid = np.isfinite(target) & (target != 0)
    if not valid.any():
        raise ValueError("There are no valid forecast targets")
    error = np.asarray(prediction, dtype=np.float64)[valid] - target[valid]
    if not np.isfinite(error).all():
        raise ValueError("Non-finite predictions must not be hidden by masking")
    return {"mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt(np.square(error).mean())), "valid_targets": int(valid.sum())}


def gap_recovered(clean_mae: float, corrupted_mae: float, repaired_mae: float,
                  tolerance: float = 1e-6) -> float | None:
    gap = corrupted_mae - clean_mae
    # Near-zero or negative damage gaps do not support a meaningful recovery ratio.
    return None if gap <= tolerance else (corrupted_mae - repaired_mae) / gap

