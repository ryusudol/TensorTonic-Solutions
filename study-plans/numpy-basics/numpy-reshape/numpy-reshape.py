import numpy as np

def reshape_array(data: list, operation: str) -> np.ndarray:
    data = np.asarray(data, dtype=np.float64)

    if operation == "flatten":
        return data.flatten()
    if operation == "transpose":
        return data.T
    if operation == "add_batch":
        return np.expand_dims(data, axis=0)