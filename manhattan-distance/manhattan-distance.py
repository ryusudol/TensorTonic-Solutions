import numpy as np

def manhattan_distance(x: list, y: list) -> float:
    x, y = (
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
    )

    # return np.linalg.norm(x - y, ord=1)
    return np.sum(np.abs(x - y))