import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model) with sinusoidal
    positional encodings.
    """
    # positions: column vector (seq_len, 1)
    pos = np.arange(seq_len, dtype=float)[:, np.newaxis]

    # even-index pairs: i = 0, 1, 2, ... for dimensions 0, 2, 4, ...
    i = np.arange(0, d_model, 2, dtype=float)            # shape (ceil(d_model/2),)

    # angle = pos / base^(2i/d_model)   -> shape (seq_len, ceil(d_model/2))
    angle = pos / (base ** (i / d_model))

    # build full (seq_len, d_model) matrix
    pe = np.zeros((seq_len, d_model), dtype=float)
    pe[:, 0::2] = np.sin(angle)          # even indices → sin
    pe[:, 1::2] = np.cos(angle[:, :pe[:, 1::2].shape[1]])  # odd indices → cos

    return pe