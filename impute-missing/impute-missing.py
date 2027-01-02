import numpy as np
from sklearn.impute import SimpleImputer

def impute_missing(X: list, strategy: str = "mean") -> np.ndarray:
    X_arr = np.asarray(X, dtype=float)

    # handle 1D input
    was_1d = X_arr.ndim == 1
    if was_1d:
        X_arr = X_arr.reshape(-1, 1)

    # columns that are entirely NaN -> fill with 0 up front
    all_nan_cols = np.isnan(X_arr).all(axis=0)
    if all_nan_cols.any():
        X_arr = X_arr.copy()
        X_arr[:, all_nan_cols] = 0.0

    X_imputed = SimpleImputer(strategy=strategy).fit_transform(X_arr)

    return X_imputed.ravel() if was_1d else X_imputed