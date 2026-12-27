import numpy as np

def softmax(x):
    x = np.asarray(x, dtype=np.float64)

    if x.ndim == 1:
        x = x - np.max(x)              # shift for stability
        e = np.exp(x)
        return e / np.sum(e)

    # 2D: subtract row-wise max (keepdims keeps shape for broadcast)
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)