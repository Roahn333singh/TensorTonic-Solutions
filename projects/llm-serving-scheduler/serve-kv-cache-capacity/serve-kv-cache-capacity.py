import math


def kv_cache_capacity(num_layers: int, num_kv_heads: int, head_dim: int, bytes_per_value: int,
                      memory_bytes: int, max_seq_len: int, block_size: int, request_lengths: list[int]) -> dict:
    """
    Returns the KV cache bytes per token and how many requests fit with reserved and with paged memory.
    """
    # Bytes per token
    num_prompts=len(request_lengths)
    h_dim=head_dim
    num_head=num_kv_heads
    byte_per_param=bytes_per_value
    num_tokens=block_size
    paged_fit=0
    # per_token_size
    b=2*num_head*head_dim*num_layers*byte_per_param

    block_acq=[]
    for i in request_lengths:
        block_acq.append(math.ceil(i/block_size))
        

    # for one step we have seq len =2048
    sp1=max_seq_len*b

    req_fits=memory_bytes//sp1
    if req_fits>num_prompts:
        req_fits=num_prompts
        

    for i in block_acq:
        space_req=i*num_tokens*b
        if   space_req<=memory_bytes:
            paged_fit+=1
            memory_bytes=memory_bytes-space_req
        else:
            break

    return {"bytes_per_token":b,"reserved_fit":req_fits,"paged_fit":paged_fit}
    
    
