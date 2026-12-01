import numpy as np

def dot_product(x: list, y: list) -> float:
    x, y = np.asarray(x), np.asarray(y)
    return np.sum(x * y)