import numpy as np


def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns:
        a tuple of two sorted coordinate lists: group and liberties.
    """
    grid = np.asarray(board, dtype=int)
    n_rows, n_cols = grid.shape

    target_color = int(grid[row, col])
    if target_color == 0:
        return ([], [])

    visited = set()
    group_coords = set()
    liberty_coords = set()

    stack = [(int(row), int(col))]
    visited.add((int(row), int(col)))

    directions = ((-1, 0), (1, 0), (0, -1), (0, 1))

    while stack:
        r, c = stack.pop()
        group_coords.add((r, c))

        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n_rows and 0 <= nc < n_cols:
                val = int(grid[nr, nc])
                if val == 0:
                    liberty_coords.add((nr, nc))
                elif val == target_color and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    stack.append((nr, nc))

    sorted_group = [[r, c] for r, c in sorted(group_coords)]
    sorted_liberties = [[r, c] for r, c in sorted(liberty_coords)]

    return (sorted_group, sorted_liberties)