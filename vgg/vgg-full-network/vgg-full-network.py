import torch
import torch.nn.functional as F


def vgg_forward(
    x: torch.Tensor,
    config: list,
    kernels: list,
    biases: list,
    classifier: dict,
) -> torch.Tensor:
    """
    Returns raw class logits with shape (B, C_classes) and the dtype of x.
    """
    # Convert NHWC -> NCHW once for PyTorch conv2d / max_pool2d ops
    out = x.permute(0, 3, 1, 2)
    k_idx = 0

    # 1. Feature extractor
    for entry in config:
        if entry == "M":
            out = F.max_pool2d(out, kernel_size=2, stride=2)
        else:
            kernel = kernels[k_idx]
            bias = biases[k_idx]
            k_idx += 1

            weight = kernel.permute(3, 2, 0, 1)  # (k, k, C_in, C_out) -> (C_out, C_in, k, k)
            out = F.conv2d(out, weight, bias, stride=1, padding=kernel.shape[0] // 2)
            out = torch.relu(out)

    # 2. Convert back to NHWC and flatten in (H, W, C) row-major order
    features = out.permute(0, 2, 3, 1)
    flat = features.reshape(features.shape[0], -1)

    # 3. Three-layer classifier head (no activation on final logits)
    h1 = torch.relu(flat @ classifier["W1"] + classifier["b1"])
    h2 = torch.relu(h1 @ classifier["W2"] + classifier["b2"])
    logits = h2 @ classifier["W3"] + classifier["b3"]

    return logits