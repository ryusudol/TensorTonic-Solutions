import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    eigenvalues = np.linalg.eigvals(m)
    return np.sort(eigenvalues)