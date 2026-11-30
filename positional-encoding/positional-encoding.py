import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    pos = np.arange(seq_len, dtype=float)[:, None]  # (seq_len, 1)
    i = np.arange((d_model + 1) // 2, dtype=float)[None, :]  # (1, (d_model + 1) // 2)
    div = np.power(base, (2 * i) / d_model)  # (1, (d_model + 1) // 2)
    angles = pos / div  # (seq_len, (d_model + 1) // 2)

    pe = np.empty((seq_len, d_model))
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles[:, :d_model // 2])

    return pe