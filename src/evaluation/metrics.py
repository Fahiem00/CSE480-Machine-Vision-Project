"""
Evaluation metrics: Accuracy, Macro-F1, and Confusion Matrix.
Pure Python and NumPy.
"""

import time
from typing import Dict, List, Optional, Tuple
import numpy as np


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes standard classification accuracy: correct / total."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if len(y_t) == 0:
        return 0.0
    return float(np.mean(y_t == y_p))


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 37,
    one_indexed: bool = True,
) -> np.ndarray:
    """
    Computes confusion matrix C of shape (num_classes, num_classes).
    C[i, j] is the count of observations with true class i and predicted class j.
    
    Args:
        y_true: Ground truth class labels.
        y_pred: Predicted class labels.
        num_classes: Total number of classes (default: 37).
        one_indexed: If True, input labels are in 1..num_classes (converts to 0..num_classes-1).
        
    Returns:
        C: (num_classes, num_classes) int64 matrix.
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)

    if one_indexed:
        y_t = y_t - 1
        y_p = y_p - 1

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_t, y_p):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def compute_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 37,
    one_indexed: bool = True,
    eps: float = 1e-12,
) -> float:
    """
    Computes unweighted macro-averaged F1 score across all classes.
    """
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes, one_indexed=one_indexed)
    f1_scores = []

    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(np.sum(cm[:, c]) - tp)
        fn = float(np.sum(cm[c, :]) - tp)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if (precision + recall) > 0:
            f1 = 2.0 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0

        f1_scores.append(f1)

    return float(np.mean(f1_scores))


class Timer:
    """Context manager and timer utility to measure execution time."""

    def __init__(self):
        self.start_time: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = time.perf_counter() - self.start_time
