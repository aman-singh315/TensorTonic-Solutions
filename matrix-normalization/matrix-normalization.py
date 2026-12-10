import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    # Write code here
    arr = np.asarray(matrix, dtype=float)
    norm_key = norm_type.lower()

    if norm_key == "l1":
        norms = np.sum(np.abs(arr), axis=axis, keepdims=True)
    elif norm_key == "l2":
        norms = np.sqrt(np.sum(arr ** 2, axis=axis, keepdims=True))
    elif norm_key in ("max", "inf", "linf"):
        norms = np.max(np.abs(arr), axis=axis, keepdims=True)
    else:
        raise ValueError(f"Unsupported norm_type: {norm_type}")

    return np.where(norms == 0.0, 0.0, arr / norms)