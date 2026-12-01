import numpy as np

def angle_features(angles: list) -> np.ndarray:
    angles = np.asarray(angles, dtype=np.float64)
    return np.stack([
        np.sin(angles),
        np.cos(angles),
        np.tan(angles),
    ])