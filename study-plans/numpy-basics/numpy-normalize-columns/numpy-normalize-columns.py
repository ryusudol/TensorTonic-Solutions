import numpy as np

def normalize(data: list) -> np.ndarray:
    data = np.asarray(data, dtype=np.float64)
    mean = np.mean(data, axis=0)
    sigma = np.std(data, axis=0)
    return (data - mean) / sigma