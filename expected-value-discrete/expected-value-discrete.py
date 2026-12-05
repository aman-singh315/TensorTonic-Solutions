import numpy as np

def expected_value_discrete(x: list, p: list) -> float:
    """
    Returns the expected value as a Python float.
    """
    values = np.asarray(x, dtype=float)
    probs = np.asarray(p, dtype=float)

    return float(np.dot(values, probs))