import numpy as np

def generate_random_array(shape: list, kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    return rng.random(shape) if kind == "uniform" else rng.standard_normal(shape)