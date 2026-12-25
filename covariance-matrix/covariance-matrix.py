import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    # Write code here
    y = np.asarray(X)
    X_c = y - y.mean(axis=0, keepdims=True)   # center columns
    N = y.shape[0]
    Sigma = (X_c.T @ X_c) / (N - 1)

    return Sigma