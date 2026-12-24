import numpy as np


def r2_score(y_true: list, y_pred: list) -> float:
    """Returns the coefficient of determination as a Python float."""
    y = np.asarray(y_true, dtype=np.float64)
    y_hat = np.asarray(y_pred, dtype=np.float64)

    if np.all(y == y[0]):
        return float(1.0 if np.array_equal(y, y_hat) else 0.0)

    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    return float(1.0 - (ss_res / ss_tot))