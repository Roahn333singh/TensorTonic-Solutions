import numpy as np


def contrastive_loss(
    a: list,
    b: list,
    y: list,
    margin: float = 1.0,
    reduction: str = "mean",
) -> float:
    """Returns the loss as a float."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)

    if a_arr.ndim == 1:
        a_arr = a_arr[None, :]
        b_arr = b_arr[None, :]

    distances = np.linalg.norm(a_arr - b_arr, axis=1)

    positive_loss = y_arr * (distances**2)
    negative_loss = (1.0 - y_arr) * (np.maximum(0.0, margin - distances) ** 2)
    pair_losses = positive_loss + negative_loss

    if reduction == "mean":
        return float(np.mean(pair_losses))
    if reduction == "sum":
        return float(np.sum(pair_losses))
    raise ValueError(f"Unsupported reduction: {reduction}")