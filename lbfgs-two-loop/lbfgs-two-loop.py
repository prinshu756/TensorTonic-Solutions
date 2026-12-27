import numpy as np

def lbfgs_direction(grad: list, s_list: list, y_list: list) -> list:
    """
    Returns the L-BFGS descent direction from the stored history.
    """
    g = np.asarray(grad, dtype=np.float64)
    s = [np.asarray(si, dtype=np.float64) for si in s_list]
    y = [np.asarray(yi, dtype=np.float64) for yi in y_list]
    m = len(s)

    # No history yet → plain steepest descent
    if m == 0:
        return (-g).tolist()

    q = g.copy()
    alpha = np.zeros(m)
    rho = np.zeros(m)

    # ---- First loop (backward) ----
    for i in range(m - 1, -1, -1):
        sy = float(np.dot(s[i], y[i]))
        if sy == 0.0:            # degenerate history entry → skip safely
            rho[i] = 0.0
            alpha[i] = 0.0
            continue
        rho[i] = 1.0 / sy
        alpha[i] = rho[i] * float(np.dot(s[i], q))
        q = q - alpha[i] * y[i]

    # ---- Initial Hessian scaling: H₀ = γI ----
    sy_last = float(np.dot(s[-1], y[-1]))
    yy_last = float(np.dot(y[-1], y[-1]))
    gamma = sy_last / yy_last if yy_last > 0.0 else 1.0
    r = gamma * q

    # ---- Second loop (forward) ----
    for i in range(m):
        beta = rho[i] * float(np.dot(y[i], r))
        r = r + s[i] * (alpha[i] - beta)

    return (-r).tolist()