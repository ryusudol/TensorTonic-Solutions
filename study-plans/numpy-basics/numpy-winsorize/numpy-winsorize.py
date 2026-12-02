import numpy as np

def winsorize(data: list, lo_q: float, hi_q: float) -> np.ndarray:
    data = np.asarray(data, dtype=np.float64)
    lo, hi = np.percentile(data, lo_q, axis=0), np.percentile(data, hi_q, axis=0)
    lo_mask, hi_mask = data < lo, data > hi
    return np.stack([
        np.clip(data, lo, hi),
        lo_mask.astype(np.float64),
        hi_mask.astype(np.float64),
    ])