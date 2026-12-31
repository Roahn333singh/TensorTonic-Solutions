import numpy as np

def baseline_predict(ratings_matrix: list, target_pairs: list) -> list:
    """
    Returns the baseline predictions for the requested user-item pairs.
    """
    # 1. Your global mean calculation
    c = 0
    s = 0
    for i in range(len(ratings_matrix)):
        for j in range(len(ratings_matrix[i])):
            if ratings_matrix[i][j] != 0:
                c += 1
                s += ratings_matrix[i][j]
            else:
                continue

    global_avg = s / c if c != 0 else 0.0
    ratings_matrix = np.array(ratings_matrix, dtype=float)

    n_users, n_items = ratings_matrix.shape

    # 2. User bias (bu) using your row-count loop
    bu = np.zeros(n_users)
    for i in range(n_users):
        p = 0
        row_diff_sum = 0.0
        for j in range(n_items):
            if ratings_matrix[i][j] != 0:
                p += 1
                row_diff_sum += ratings_matrix[i][j] - global_avg
        bu[i] = row_diff_sum / p if p != 0 else 0.0

    # 3. Item bias (bi) using the same pattern down each column
    bi = np.zeros(n_items)
    for j in range(n_items):
        q = 0
        col_diff_sum = 0.0
        for i in range(n_users):
            if ratings_matrix[i][j] != 0:
                q += 1
                col_diff_sum += ratings_matrix[i][j] - global_avg
        bi[j] = col_diff_sum / q if q != 0 else 0.0

    # 4. Predict for each (u, i) pair in target_pairs
    preds = []
    for u, i in target_pairs:
        preds.append(float(global_avg + bu[u] + bi[i]))

    return preds