import math

def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    # Write code here
    if k < 0:
        return {"pmf": 0.0, "cdf": 0.0}
    if k > n:
        return {"pmf": 0.0, "cdf": 1.0}

    def _pmf(successes: int) -> float:
        return math.comb(n, successes) * (p ** successes) * ((1.0 - p) ** (n - successes))

    pmf_val = _pmf(k)
    cdf_val = sum(_pmf(i) for i in range(k + 1))

    return {
        "pmf": float(pmf_val),
        "cdf": float(cdf_val),
    }