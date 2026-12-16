"""
Threshold selection and binary metrics.

PR-AUC is reported as average precision (AP) for every method and dataset.
The submitted manuscript mixed two definitions (trapezoidal auc(recall,
precision) for the QBPSO row on NSL-KDD, AP for the baselines and for
UNSW-NB15). The trapezoidal value is still returned as PR_AUC_trapz for
continuity, but tables use PR_AUC (= AP).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score, auc, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)


def pr_auc_trapezoid(y_true, scores) -> float:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    return float(auc(recall, precision))


def pr_auc(y_true, scores, method: str = "ap") -> float:
    if method == "ap":
        return float(average_precision_score(y_true, scores))
    if method == "trapezoid":
        return pr_auc_trapezoid(y_true, scores)
    raise ValueError(method)


def select_threshold_f1(y_true, scores):
    """Threshold maximising F1 on the given (validation) data."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5, float("nan")
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    i = int(np.nanargmax(f1))
    return float(thresholds[i]), float(f1[i])


def binary_metrics(y_true, scores, threshold: float) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "Macro_F1": f1_score(y_true, pred, average="macro", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, pred),
        "MCC": matthews_corrcoef(y_true, pred),
        "ROC_AUC": roc_auc_score(y_true, scores),
        "PR_AUC": average_precision_score(y_true, scores),
        "PR_AUC_trapz": pr_auc_trapezoid(y_true, scores),
        "FPR": fp / max(fp + tn, 1),
        "FNR": fn / max(fn + tp, 1),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Threshold": float(threshold),
    }
