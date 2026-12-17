import numpy as np
# import math
def adagrad_step(w: list, g: list, G: list, lr: float = 0.01, eps: float = 1e-8) -> dict:
    """
    Returns a dictionary with new_w and new_G.
    """
    # Write code here
    w_=np.array(w)
    g_=np.array(g)
    G_=np.array(G)
    eps_=np.array(eps)
    # lr_=np.array(lr)
    Gt = G_ + (g_ * g_)

    wt=w_ - lr * (g_/np.sqrt(Gt+eps_))

    return {"new_w":wt,"new_G":Gt}