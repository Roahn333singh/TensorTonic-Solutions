def k_means_assignment(points: list, centroids: list) -> list:
    """
    Returns the nearest-centroid index for every point.
    """
    result = []
    for p in points:
        best_idx, best_dist = 0, float("inf")
        for j, c in enumerate(centroids):
            d = sum((pi - ci) ** 2 for pi, ci in zip(p, c))
            if d < best_dist:
                best_dist, best_idx = d, j
        result.append(best_idx)
    return result