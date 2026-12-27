import numpy as np
import pandas as pd 

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.

    g.shape == g_clip.shape(True)
    g_clip = if g<max_norm else g*(m/sdg)
    """
    # Write code here
    g  = np.asarray(g)
    g_clipped = []
    squ = np.square(g)
    sq = squ.sum()
    l2_norm = np.sqrt(sq)
    for i in range(len(g)):
        if(l2_norm <= max_norm):
            g_clipped.append(g[i])
        else:
            g_clipped.append(g[i]*(max_norm/l2_norm))
        
    g_up = np.asarray(g_clipped)
    return g_up