import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    v = np.asarray(v, dtype=float)
    norms = np.linalg.norm(v, axis=-1)
    return norms