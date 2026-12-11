import torch
import math

def kv_cache_decode_step(
    query: torch.Tensor, new_key: torch.Tensor, new_value: torch.Tensor,
    key_cache: torch.Tensor, value_cache: torch.Tensor,
    num_query_heads: int, num_kv_heads: int,
) -> dict:
    """
    Returns a dict of tensors: output, new_key_cache, new_value_cache.
    """
    B,T,D=query.shape
    new_key_cache=torch.cat([key_cache,new_key.unsqueeze(2)],dim=2)
    new_value_cache=torch.cat([value_cache,new_value.unsqueeze(2)],dim=2)
    # D=new_key_cache.shape[1] * new_key_cache.shape[3]
    # H_dim=D//num_query_heads
    query_ = query.reshape(B, num_kv_heads, num_query_heads // num_kv_heads, D)
    attn=query_ @ new_key_cache.transpose(2,3) / math.sqrt(D)

    norm_=torch.softmax(attn,dim=-1)

    output= norm_ @ new_value_cache
    output=output.reshape(B,T,D)

    return {"output":output,"new_key_cache":new_key_cache,"new_value_cache":new_value_cache}
    
    
