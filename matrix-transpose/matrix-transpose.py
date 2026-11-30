import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    rows, cols = len(A), len(A[0])
    res = np.empty((cols, rows))

    for r in range(rows):
        for c in range(cols):
            res[c, r] = A[r][c]

    return res