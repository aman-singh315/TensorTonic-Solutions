from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    arr = np.asarray(x, dtype=float)
    arr_mean = float(np.mean(arr))
    arr_median = float(np.median(arr))

    #Now mode and if ties then smallest number
    counts = Counter(arr.tolist())
    arr_mode = min(counts.keys() , key= lambda y: (-counts[y] , y))
    return{
        "mean" : arr_mean,
        "median" : arr_median,
        "mode" : float(arr_mode)
    }
        
        