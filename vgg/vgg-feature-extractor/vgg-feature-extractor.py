import torch
import torch.nn.functional as F


def vgg_features(
    x: torch.Tensor, config: list, kernels: list, biases: list
) -> torch.Tensor:
    """
    Returns the VGG features in NHWC layout with the dtype of x.
    """
    out = x.permute(0, 3, 1, 2)  # NHWC -> NCHW
    k_idx = 0

    for entry in config:
        if entry == "M":
            out = F.max_pool2d(out, kernel_size=2, stride=2)
        else:
            kernel = kernels[k_idx]
            bias = biases[k_idx]
            k_idx += 1

            k = kernel.shape[0]
            weight = kernel.permute(3, 2, 0, 1)  # (k, k, C_in, C_out) -> (C_out, C_in, k, k)
            out = F.conv2d(out, weight, bias, stride=1, padding=k // 2)
            out = torch.relu(out)

    return out.permute(0, 2, 3, 1)  # NCHW -> NHWC