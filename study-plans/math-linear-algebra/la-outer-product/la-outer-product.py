import numpy as np

def outer_product(u: list, v: list) -> np.ndarray:
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    return np.outer(u, v)