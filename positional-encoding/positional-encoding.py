import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    pe = np.empty((seq_len, d_model))

    for pos in range(seq_len):
        for i in range(d_model):
            if i % 2 == 0:
                pe[pos, i] = np.sin(pos / np.power(base, i / d_model))
            else:
                pe[pos, i] = np.cos(pos / np.power(base, (i - 1) / d_model))

    return pe