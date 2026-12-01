import numpy as np

def outer_sum(a: list, b: list) -> np.ndarray:
    a, b = (
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
    )
    return a[:, None] + b[None, :]