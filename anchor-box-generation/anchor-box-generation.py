import math

def generate_anchors(
    feature_size: int,
    image_size: float,
    scales: list[float],
    aspect_ratios: list[float],
) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    stride = image_size / feature_size
    
    # Precompute half-widths and half-heights for all (scale, ratio) pairs
    box_halves = [
        (0.5 * s * math.sqrt(r), 0.5 * s / math.sqrt(r))
        for s in scales
        for r in aspect_ratios
    ]
    
    anchors = []
    for i in range(feature_size):
        cy = (i + 0.5) * stride
        for j in range(feature_size):
            cx = (j + 0.5) * stride
            for half_w, half_h in box_halves:
                anchors.append([
                    float(cx - half_w),
                    float(cy - half_h),
                    float(cx + half_w),
                    float(cy + half_h),
                ])
                
    return anchors