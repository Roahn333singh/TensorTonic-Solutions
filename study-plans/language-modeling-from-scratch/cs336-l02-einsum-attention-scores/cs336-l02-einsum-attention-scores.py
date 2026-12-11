import torch
import math
def attention_scores(q: torch.Tensor, k: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns scores of shape (batch, heads, query_length, key_length).
    """
    B,T1,D= q.shape
    m,T2,d=k.shape
    
    h_dim=D//num_heads
    

    q = q.reshape(B, T1, num_heads, h_dim).transpose(1,2)  
    k = k.reshape(B, T2, num_heads, h_dim).transpose(1,2)
    
    attn=(q @ k.transpose(2,3))/math.sqrt(h_dim)

    return attn
    
