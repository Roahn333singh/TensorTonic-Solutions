import torch


def vision_transformer_patchify(
    images: torch.Tensor,
    patch_height: int,
    patch_width: int,
) -> dict:
    """
    Split a batch of images (B, C, H, W) into non-overlapping patches.
    Token order: grid row -> grid column.
    Within-patch flatten order: channel -> local row -> local column.
    """
    batch_size, channels, height, width = images.shape
    grid_rows = height // patch_height
    grid_cols = width // patch_width
    patch_count = grid_rows * grid_cols


    reshaped = images.reshape(
        batch_size,
        channels,
        grid_rows,
        patch_height,
        grid_cols,
        patch_width,
    )


    permuted = reshaped.permute(0, 2, 4, 1, 3, 5)

 
    tokens = permuted.reshape(
        batch_size,
        patch_count,
        channels * patch_height * patch_width,
    )

    row_idx = torch.arange(grid_rows, device=images.device, dtype=torch.int64)
    col_idx = torch.arange(grid_cols, device=images.device, dtype=torch.int64)
    grid_r, grid_c = torch.meshgrid(row_idx, col_idx, indexing="ij")
    coordinates = torch.stack(
        (grid_r.reshape(-1), grid_c.reshape(-1)),
        dim=-1,
    )

    return {
        "tokens": tokens,
        "coordinates": coordinates,
    }