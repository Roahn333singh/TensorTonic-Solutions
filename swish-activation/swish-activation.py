import numpy as np
import torch

def swish(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    x=torch.tensor(x)

    return np.array((x*torch.sigmoid(x)))
    