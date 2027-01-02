import numpy as np


def temperature_data_mixture(
    token_counts: list,
    alpha: int | float,
    training_budget: int,
) -> dict:
    """
    Returns a dict: probabilities, expected_tokens, expected_epochs (float64 arrays).
    """
    n = len(token_counts)
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {
            "probabilities": empty.copy(),
            "expected_tokens": empty.copy(),
            "expected_epochs": empty.copy(),
        }

    counts = np.asarray(token_counts, dtype=np.float64)
    alpha_f = np.float64(alpha)
    budget_f = np.float64(training_budget)

    positive_mask = counts > 0.0
    probs = np.zeros(n, dtype=np.float64)

    if np.any(positive_mask):
        if alpha_f == 0.0:
            probs[positive_mask] = 1.0 / np.sum(positive_mask)
        else:
            log_counts = np.log(counts[positive_mask])
            # Shift BEFORE multiplying by alpha to avoid inf - inf = NaN
            shifted = alpha_f * (log_counts - np.max(log_counts))
            weights = np.exp(shifted)
            probs[positive_mask] = weights / np.sum(weights)

    expected_tokens = budget_f * probs
    expected_epochs = np.divide(
        expected_tokens,
        counts,
        out=np.zeros(n, dtype=np.float64),
        where=positive_mask,
    )

    return {
        "probabilities": probs,
        "expected_tokens": expected_tokens,
        "expected_epochs": expected_epochs,
    }