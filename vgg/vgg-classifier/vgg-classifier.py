import torch
def vgg_classifier(features: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                   W2: torch.Tensor, b2: torch.Tensor,
                   W3: torch.Tensor, b3: torch.Tensor) -> torch.Tensor:
    """
    Returns the raw class logits with shape (B, K) and the dtype of features.
    """

    B,H,W,C=features.shape

    flatten=features.reshape(B,H*W*C)
    h1=torch.relu(flatten@W1+b1)
    h2=torch.relu(h1@W2 + b2) 
    logits=h2@W3 +b3

    return logits
        
    
    
