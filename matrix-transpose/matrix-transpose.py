import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    #converting the list into numpy arrat
    arr = np.asarray(A)
    M, N = arr.shape
    trans = np.empty((N,M), dtype=arr.dtype)
    
    for i in range(M):
        for j in range(N):
            trans[j][i] = arr[i][j]
    return trans
