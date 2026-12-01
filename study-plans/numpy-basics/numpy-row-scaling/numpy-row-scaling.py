import numpy as np

def scale_rows(data: list, weights: list) -> np.ndarray:
    data, weights = (
        np.asarray(data, dtype=np.float64),
        np.asarray(weights, dtype=np.float64),
    )
    return data * weights[:, np.newaxis]