import torch
import torch.nn.functional as F


def max_pool2d(x: torch.Tensor, kernel_size: int, stride: int) -> torch.Tensor:
    """
    Returns the max-pooled tensor with shape (B, H_out, W_out, C)
    in NHWC layout and the dtype of x.
    """
    # NHWC (B, H, W, C) -> NCHW (B, C, H, W)
    x_nchw = x.permute(0, 3, 1, 2)

    # Apply 2D max pooling (no padding, floor output dimensions)
    pooled_nchw = F.max_pool2d(x_nchw, kernel_size=kernel_size, stride=stride)

    # NCHW (B, C, H_out, W_out) -> NHWC (B, H_out, W_out, C)
    return pooled_nchw.permute(0, 2, 3, 1)