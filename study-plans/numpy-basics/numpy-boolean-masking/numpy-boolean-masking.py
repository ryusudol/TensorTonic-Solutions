import numpy as np

def row_summary(data: list, threshold: float) -> np.ndarray:
    data = np.asarray(data, dtype=np.float64)
    
    mask = data > threshold
    any_row = np.any(mask, axis=1, keepdims=True)
    all_row = np.all(mask, axis=1, keepdims=True)

    return np.stack([
        mask.astype(np.float64),
        np.where(any_row, data, 0.),
        np.where(all_row, data, 0.),
    ])