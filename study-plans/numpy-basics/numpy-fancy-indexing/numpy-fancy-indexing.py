import numpy as np

def select_by_index(arr: list, indices: list, axis: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    return arr[indices, :] if axis == 0 else arr[:, indices]