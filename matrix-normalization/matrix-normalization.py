import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    if norm_type == "l1":
        norms = np.sum(np.abs(m), axis=axis, keepdims=True)
    elif norm_type == "l2":
        norms = np.linalg.norm(m, axis=axis, keepdims=True)
    else:
        norms = np.max(np.abs(m), axis=axis, keepdims=True)
    
    return np.divide(m, norms, out=np.zeros_like(m), where=norms != 0)