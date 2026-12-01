"""Classification and precipitation-class evaluation metrics."""

import math

import numpy as np
from sklearn.metrics import confusion_matrix, mean_squared_error


def make_class_bins(intervals):
    """Return bin edges and interval midpoints.

    Intervals must be ordered, non-overlapping, and contiguous. Bins are
    left-inclusive and right-exclusive, matching the original implementation.
    """
    if not intervals:
        raise ValueError("At least one class interval is required.")

    normalized = [(float(low), float(high)) for low, high in intervals]
    for low, high in normalized:
        if not low < high:
            raise ValueError(f"Invalid class interval: {(low, high)}")

    for previous, current in zip(normalized, normalized[1:]):
        if previous[1] != current[0]:
            raise ValueError("Class intervals must be contiguous and ordered.")

    edges = [low for low, _ in normalized] + [normalized[-1][1]]
    means = [(low + high) / 2 for low, high in normalized]
    return edges, means


def to_class_indices(values, bin_edges):
    """Assign values to left-inclusive, right-exclusive precipitation classes."""
    series = values if isinstance(values, np.ndarray) else np.asarray(values)
    indices = np.digitize(series, bin_edges[1:-1], right=False)
    valid = (series >= bin_edges[0]) & (series < bin_edges[-1])
    return indices[valid].astype(int), valid


def calc_metrics(y_true_cls, y_pred_cls, class_means):
    """Calculate ACC, RMSE, RSE, POD, FAR, CSI, and the confusion matrix."""
    labels = range(len(class_means))
    matrix = confusion_matrix(y_true_cls, y_pred_cls, labels=labels)

    total = matrix.sum()
    hits = np.trace(matrix)
    false_alarms = np.triu(matrix, k=1).sum()
    misses = np.tril(matrix, k=-1).sum()

    true_values = np.asarray(class_means)[np.asarray(y_true_cls, dtype=int)]
    predicted_values = np.asarray(class_means)[np.asarray(y_pred_cls, dtype=int)]
    rmse = math.sqrt(mean_squared_error(true_values, predicted_values))
    standard_deviation = true_values.std(ddof=0)

    return {
        "ACC": hits / total if total else float("nan"),
        "RMSE": rmse,
        "RSE": (
            rmse / standard_deviation
            if standard_deviation > 0
            else float("nan")
        ),
        "POD": (
            hits / (hits + misses)
            if hits + misses > 0
            else float("nan")
        ),
        "FAR": (
            false_alarms / (false_alarms + hits)
            if false_alarms + hits > 0
            else float("nan")
        ),
        "CSI": (
            hits / (hits + false_alarms + misses)
            if hits + false_alarms + misses > 0
            else float("nan")
        ),
        "ConfusionMatrix": matrix,
    }