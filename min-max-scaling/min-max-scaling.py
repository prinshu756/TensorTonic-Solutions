import numpy as np

def min_max_scaling(data):
    a = np.asarray(data, dtype=float)

    if a.ndim == 1:
        mn, mx = a.min(), a.max()
        rng = mx - mn
        return np.zeros_like(a) if rng == 0 else (a - mn) / rng

    mn = a.min(axis=0, keepdims=True)
    mx = a.max(axis=0, keepdims=True)
    rng = mx - mn
    rng_safe = np.where(rng == 0, 1.0, rng)      # avoid 0/0
    out = (a - mn) / rng_safe
    out = np.where(rng == 0, 0.0, out)           # constant cols → 0.0
    return out
    