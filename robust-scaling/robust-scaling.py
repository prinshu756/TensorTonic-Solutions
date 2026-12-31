import statistics as stat
import numpy as np

def robust_scaling(values: list) -> list:
    if len(values) == 0:
        return []

    if len(values) < 2:
        # single value → centred at itself, zero spread
        return [0.0]

    # Sort ONCE — every downstream operation needs sorted order
    s = sorted(values)
    n = len(s)
    half = n // 2

    q2 = stat.median(s)

    if n % 2:                                # odd: exclude median
        lower = s[:half]
        upper = s[half + 1:]
    else:                                    # even: split cleanly
        lower = s[:half]
        upper = s[half:]

    q1 = stat.median(lower)
    q3 = stat.median(upper)

    den = q3 - q1
    if den == 0:
        return [0.0] * n                     # constant input → all zeros

    return [float((v - q2) / den) for v in values]   # preserve input order