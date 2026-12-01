import numpy as np

def norm_diff(a: list, b: list, lo: float, hi: float) -> np.ndarray:
    a, b = (
        np.asarray(a, dtype=np.float64).clip(lo, hi),
        np.asarray(b, dtype=np.float64).clip(lo, hi),
    )
    return np.abs(a - b) / (hi - lo)