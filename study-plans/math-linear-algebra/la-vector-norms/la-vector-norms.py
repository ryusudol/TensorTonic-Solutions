import numpy as np

def vector_norms(v: list) -> np.ndarray:
    l1 = np.sum(np.abs(v))
    l2 = np.linalg.norm(v)
    inf = np.max(np.abs(v))
    return np.stack([l1, l2, inf], dtype=np.float64)