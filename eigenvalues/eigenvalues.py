import numpy as np

def quadratic(a, b, c):
    disc = b*b - 4*a*c
    if disc < 0:
        return ()
    if disc == 0:
        return (-b / (2*a),)
    s = np.sqrt(disc)
    return ((-b + s) / (2*a), (-b - s) / (2*a))

def calculate_eigenvalues(matrix):
    X = np.asarray(matrix, dtype=np.float64)
    n = X.shape[0]
    if n == 1:
        return np.array([X[0, 0]])
    if n == 2:
        roots = quadratic(1.0, -np.trace(X), np.linalg.det(X))
        return np.sort(np.array(roots, dtype=np.float64))
    # general n: use np.linalg.eigvals
    vals = np.linalg.eigvals(X)
    real = vals[np.isclose(vals.imag, 0)].real
    return np.sort(real)