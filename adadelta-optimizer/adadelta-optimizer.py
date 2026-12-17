import numpy as np

def adadelta_step(w: list, grad: list, E_grad_sq: list, E_update_sq: list, rho: float = 0.9, eps: float = 1e-6) -> dict:
    """
    Returns a dictionary with new_w, new_E_grad_sq, and new_E_update_sq.
    """
    # Write code here
    w=np.array(w)
    grad=np.array(grad)
    E_grad_sq=np.array(E_grad_sq)
    E_update_sq=np.array(E_update_sq)

    Egt=rho*E_grad_sq+(1-rho)*(grad*grad)

    delta_wt=-(np.sqrt((E_update_sq+eps)/(Egt+eps))*grad)

    Ewt=rho*E_update_sq+(1-rho)*(delta_wt*delta_wt)

    wt=w+delta_wt

    return {"new_w":wt,"new_E_grad_sq":Egt,"new_E_update_sq":Ewt}