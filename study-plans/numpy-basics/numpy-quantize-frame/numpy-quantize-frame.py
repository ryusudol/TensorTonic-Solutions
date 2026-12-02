import numpy as np

def quantize_and_frame(data: list, decimals: int, pad_width: int) -> np.ndarray:
    data = np.asarray(data, dtype=np.float64)
    return np.stack([
        np.pad(np.round(data, decimals), pad_width),
        np.pad(np.floor(data), pad_width),
        np.pad(np.ceil(data), pad_width),
    ])