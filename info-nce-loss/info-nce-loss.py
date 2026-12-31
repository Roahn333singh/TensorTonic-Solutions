import numpy as np


def info_nce_loss(Z1: list, Z2: list, temperature: float = 0.1) -> float:
    """
    Returns the loss as a float.
    """
    z1 = np.asarray(Z1, dtype=np.float64)
    z2 = np.asarray(Z2, dtype=np.float64)

    # 1. Pairwise similarity logits scaled by temperature: (N, N)
    logits = (z1 @ z2.T) / temperature

    # 2. Subtract row maximum for numerical stability before exp
    shifted = logits - np.max(logits, axis=1, keepdims=True)

    # 3. Log-sum-exp denominator per row and diagonal positive logits
    log_denom = np.log(np.sum(np.exp(shifted), axis=1))
    pos_logits = np.diag(shifted)

    # 4. Negative log-likelihood of positive pairs, averaged over batch
    loss = np.mean(log_denom - pos_logits)
    return float(loss)