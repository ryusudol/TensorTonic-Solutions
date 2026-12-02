import numpy as np

def row_extremes(data: list) -> np.ndarray:
    data = np.asarray(data, dtype=np.float64)
    return np.stack([
        np.max(data, axis=1),
        np.argmax(data, axis=1).astype(np.float64),
        np.min(data, axis=1),
        np.argmin(data, axis=1).astype(np.float64),
    ])