import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    # Write code here
    arr = np.asarray(X, dtype=float)
    n_samples , n_features = arr.shape
    #center each featrurea nd cal sample cov matrix
    centered = arr - np.mean(arr, axis=0 , keepdims=True)
    conv_mat = (centered.T @ centered) / (n_samples - 1)

    stds = np.std(arr , axis=0, ddof=1)
    denom = np.outer(stds , stds)

    return (conv_mat / denom)