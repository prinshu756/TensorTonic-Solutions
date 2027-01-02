def winsorize(values: list, lower_pct: float, upper_pct: float) -> list:
    """
    Returns values clipped to the interpolated percentile bounds.
    """
    # Write code here
    a = sorted(values)
    n = len(a)
    def pct(p):
        k = (n - 1) * p / 100
        lo = int(k)
        hi = min(lo + 1, n - 1)
        return a[lo] + (k - lo) * (a[hi] - a[lo])
    lo_b, hi_b = pct(lower_pct), pct(upper_pct)
    return [max(lo_b, min(hi_b, v)) for v in values]