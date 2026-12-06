import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    arr = np.asarray(x, dtype=float)
    is_valid = (arr == 0.0) | (arr == 1.0)

    pmf = np.where(
        is_valid,
        (p ** arr) * ((1.0 - p) ** (1.0 - arr)),
        0.0
    )
    return{
        "pmf" : pmf,
        "mean" : float(p),
        "variance": float(p * (1.0 - p))
    }