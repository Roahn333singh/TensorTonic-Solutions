import numpy as np


def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    arr = np.asarray(x, dtype=np.float64)
    centered = arr - np.mean(arr)
    variance = np.sum(centered ** 2) / (arr.size - 1)
    standard_deviation = np.sqrt(variance)

    return {
        "variance": float(variance),
        "standard_deviation": float(standard_deviation),
    }