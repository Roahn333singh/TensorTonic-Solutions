import torch
import torch.nn.functional as F


def local_response_normalization(
    x: torch.Tensor, k: float, n: int, alpha: float, beta: float
) -> torch.Tensor:
    """
    Returns the channel-normalized tensor in NHWC layout with the shape and dtype of x.
    """
    orig_dtype = x.dtype
    x_nchw = x.permute(0, 3, 1, 2)
    y_nchw = F.local_response_norm(
        x_nchw, size=n, alpha=alpha, beta=beta, k=k
    )
    return y_nchw.permute(0, 2, 3, 1).to(dtype=orig_dtype)