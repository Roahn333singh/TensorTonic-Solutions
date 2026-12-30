import numpy as np

def ridge_regression(X: list, y: list, lam: float) -> list:
    """
    Returns the ridge-regression weight vector.
    """
    # Write code here
    X=np.array(X) # 3x2 @ 2x3 -> 3x3
    y=np.array(y)
    s=X.shape[1]

    return np.linalg.inv((X.T@X)+ lam*np.eye(s))@ (X.T@y)