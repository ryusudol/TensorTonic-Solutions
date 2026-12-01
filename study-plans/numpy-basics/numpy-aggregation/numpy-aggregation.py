import numpy as np

def summarize(data: list, axis: int) -> np.ndarray:
    data = np.asarray(data, dtype=np.float64)
    return np.stack([
        np.mean(data, axis=axis),
        np.std(data, axis=axis),
        np.min(data, axis=axis),
        np.max(data, axis=axis),
    ])