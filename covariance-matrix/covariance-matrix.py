import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    #lets find the mean
    arr = np.asarray(X, dtype=float)
    N = len(arr)
    arr_mean = np.mean(arr, axis=0)

    X_C = X - arr_mean

    #now lets compute the final
    X_C_T = np.transpose(X_C)
    F = np.matmul(X_C_T , X_C)
    output = F / (N - 1)
    return output
    