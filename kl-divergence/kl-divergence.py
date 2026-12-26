import numpy as np

def kl_divergence(p: list, q: list, eps: float = 1e-12) -> float:
    """
    Returns the divergence as a float.
    """
    # Write code here
    if len(p) != len(q):
        raise ValueError("p and q must have the same length")
    if len(p) == 0:
        raise ValueError("p and q must be non-empty")

    total = 0.0
    for pi, qi in zip(p, q):
        if pi < 0.0 or qi < 0.0:
            raise ValueError("probabilities must be non-negative")
        if pi == 0.0:
            continue                      # 0 * log(0/q) = 0
        qi_safe = qi if qi > eps else eps  # avoid log(0) / division by zero
        total += pi * math.log(pi / qi_safe)
    return total
