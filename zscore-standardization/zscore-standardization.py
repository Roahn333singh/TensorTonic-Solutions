import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    arr = np.asarray(X, dtype=np.float64)
    
    mean = np.mean(arr, axis=axis, keepdims=True)
    std = np.std(arr, axis=axis, ddof=0, keepdims=True)
    
    safe_std = np.where(std > eps, std, 1.0)
    z = np.where(std > eps, (arr - mean) / safe_std, 0.0)
    
    return z