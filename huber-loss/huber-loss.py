import numpy as np

def huber_loss(y_true: list, y_pred: list, delta: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    y_true=np.array(y_true)
    y_pred=np.array(y_pred)

    e=y_true-y_pred
    # e_norm=np.linalg.norm(e)
    n=np.where(np.abs(e)<=delta,0.5*(e*e),delta*(np.abs(e)-0.5*delta))

    return np.mean(n)

