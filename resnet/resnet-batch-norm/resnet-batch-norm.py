import torch
import torch.nn as nn
def batch_norm_block(
    x: torch.Tensor,
    W1: torch.Tensor,
    W2: torch.Tensor,
    gamma1: torch.Tensor,
    beta1: torch.Tensor,
    gamma2: torch.Tensor,
    beta2: torch.Tensor,
    mode: str,
) -> dict:
    """
    Returns a dictionary with output, a tensor with the shape and dtype of x, and mode, the supplied string.
    """
    eps=10**-5
    relu = nn.ReLU(inplace=False)
    def bn1(x1):
        return gamma1*((x1-torch.mean(x1,dim=0,keepdim=True))/torch.sqrt(torch.var(x1,dim=0,keepdim=True,correction=0)+eps))+beta1

    def bn2(x2):
        return gamma2*((x2-torch.mean(x2,dim=0,keepdim=True))/torch.sqrt(torch.var(x2,dim=0,keepdim=True,correction=0)+eps))+beta2

    
    
    if mode == "pre":
        return {"output":relu(bn2(relu(bn1(x))@W1))@W2 + x,"mode":mode}

    if mode == "post":
        return {"output":relu(bn2(relu(bn1(x@W1))@W2)+ x),"mode":mode}