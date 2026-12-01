import numpy as np

def generate_random_array(shape: list, kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    return rng.uniform(low=0.0, high=1.0, size=shape) if kind == "uniform" else rng.normal(loc=0, scale=1, size=shape)