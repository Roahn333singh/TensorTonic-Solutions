def interaction_features(X: list) -> list:
    """
    Returns original features followed by unique pairwise products.
    """
    result = []
    for row in X:
        d = len(row)
        out = list(row)
        for i in range(d):
            for j in range(i + 1, d):
                out.append(row[i] * row[j])
        result.append(out)
    return result