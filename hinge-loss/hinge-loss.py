import numpy as np


def hinge_loss(
    y_true: list, y_score: list, margin: float = 1.0, reduction: str = "mean"
) -> float:
    """
    Returns the loss as a float.
    """
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)

    losses = np.maximum(0.0, margin - y * s)

    if reduction == "mean":
        return float(np.mean(losses))
    elif reduction == "sum":
        return float(np.sum(losses))
    else:
        raise ValueError(f"Unsupported reduction: {reduction!r}. Use 'mean' or 'sum'.")