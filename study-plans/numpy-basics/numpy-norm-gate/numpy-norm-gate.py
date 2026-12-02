import numpy as np

def norm_gate(X: list, W: list, threshold: float) -> np.ndarray:
    X, W = (
        np.asarray(X, dtype=np.float64),
        np.asarray(W, dtype=np.float64),
    )
    Z = X @ W
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    return np.where(norms >= threshold, Z, 0.)