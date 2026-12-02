import numpy as np

def sort_with_indices(data: list, axis: int) -> np.ndarray:
    data = np.asarray(data, dtype=np.float64)
    return np.stack([
        np.sort(data, axis=axis),
        np.argsort(data, axis=axis).astype(np.float64),
    ])