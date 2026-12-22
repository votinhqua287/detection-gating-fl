"""Classification metrics for the Sensors rebuild (numpy, no sklearn dep)."""
from __future__ import annotations

import numpy as np


def per_class_recall(y_true, y_pred, num_classes: int) -> np.ndarray:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    rec = np.zeros(num_classes)
    for c in range(num_classes):
        m = y_true == c
        rec[c] = (y_pred[m] == c).mean() if m.any() else np.nan
    return rec


def per_class_f1(y_true, y_pred, num_classes: int) -> np.ndarray:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    f1 = np.zeros(num_classes)
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        f1[c] = 2 * tp / denom if denom > 0 else 0.0
    return f1


def macro_f1(y_true, y_pred, num_classes: int) -> float:
    return float(np.mean(per_class_f1(y_true, y_pred, num_classes)))


def balanced_accuracy(y_true, y_pred, num_classes: int) -> float:
    return float(np.nanmean(per_class_recall(y_true, y_pred, num_classes)))


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
