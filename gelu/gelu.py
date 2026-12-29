import math
import numpy as np
from scipy import special
def gelu(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    x=np.array(x)
    # Write code here
    gelu=(x/2)*(1+(special.erf(x/math.sqrt(2))))
    return gelu
    