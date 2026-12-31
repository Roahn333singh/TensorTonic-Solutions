import numpy as np


def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T = np.asarray(T, dtype=float)
    p = np.asarray(points, dtype=float)

    single = p.ndim == 1
    if single:
        p = p[None, :]  # (1, 3)

    ph = np.hstack([p, np.ones((p.shape[0], 1))])  # (N, 4)
    out = (ph @ T.T)[:, :3]                         # (N, 3)

    return out[0] if single else out