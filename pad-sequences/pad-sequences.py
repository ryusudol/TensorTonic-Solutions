import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    N, L = len(seqs), max_len if max_len else max((len(seq) for seq in seqs), default=0)
    res = np.full((N, L), pad_value)

    for i, seq in enumerate(seqs):
        length = min(L, len(seq))
        res[i, :length] = seq[:length]
    
    return res