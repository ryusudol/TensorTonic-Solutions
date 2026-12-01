import numpy as np

def create_filled_array(shape: list, kind: str) -> np.ndarray:
    return np.zeros(shape, dtype=float) if kind == "zeros" else np.ones(shape, dtype=float)