import numpy as np

def adam_step(
    param: list,
    grad: list,
    m: list,
    v: list,
    t: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    param, grad, m, v = (
        np.asarray(param, dtype=float),
        np.asarray(grad, dtype=float),
        np.asarray(m, dtype=float),
        np.asarray(v, dtype=float),
    )
    
    m = beta1 * m + (1.0 - beta1) * grad
    v = beta2 * v + (1.0 - beta2) * np.power(grad, 2)
    m_hat = m / (1.0 - np.power(beta1, t))
    v_hat = v / (1.0 - np.power(beta2, t))
    
    param -= lr * (m_hat / (np.sqrt(v_hat) + eps))

    return param, m, v
