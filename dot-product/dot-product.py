import numpy as np

def dot_product(x: list, y: list) -> float:
    x, y = (
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
    )
    
    return float(np.dot(x, y))