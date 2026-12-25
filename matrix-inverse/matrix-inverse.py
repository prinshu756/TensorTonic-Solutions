import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a float64 NumPy array, or None if singular.
    """
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square 2D array")

    n = A.shape[0]
    tol = 1e-12
    aug = np.hstack([A.copy(), np.eye(n, dtype=np.float64)])   # [A | I], shape (n, 2n)

    for col in range(n):
        # 1) Partial pivot: largest |entry| in this column among rows col..n-1
        pivot_row = col + int(np.argmax(np.abs(aug[col:, col])))
        if abs(aug[pivot_row, col]) <= tol:
            return None                                        # singular

        # 2) Swap pivot row into place
        if pivot_row != col:
            aug[[col, pivot_row]] = aug[[pivot_row, col]]

        # 3) Scale pivot row so the pivot becomes 1
        aug[col] /= aug[col, col]

        # 4) Eliminate this column from EVERY other row
        for r in range(n):
            if r != col and aug[r, col] != 0.0:
                aug[r] -= aug[r, col] * aug[col]

    return aug[:, n:].copy()                                   # right half, float64