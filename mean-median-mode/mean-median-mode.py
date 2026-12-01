from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    x = np.asarray(x, dtype=float)
    
    mean = np.mean(x)
    median = np.median(x)
    mode = Counter(x).most_common()[0][0]
    
    return {
        "mean": mean,
        "median": median,
        "mode": mode,
    }