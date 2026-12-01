import numpy as np

def euclidean_distance(x: list, y: list) -> float:
    x, y = (
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
    )

    return np.linalg.norm(x - y)