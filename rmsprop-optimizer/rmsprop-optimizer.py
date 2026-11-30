import numpy as np

def rmsprop_step(
    w: list,
    g: list,
    s: list,
    lr: float = 0.001,
    beta: float = 0.9,
    eps: float = 1e-8,
) -> tuple[list, list]:
    w, g, s = (
        np.asarray(w, dtype=float),
        np.asarray(g, dtype=float),
        np.asarray(s, dtype=float),
    )

    s = beta * s + (1 - beta) * np.power(g, 2)
    w -= lr * g / np.sqrt(s + eps)

    return w, s
