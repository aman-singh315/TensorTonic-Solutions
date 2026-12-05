import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    arr = np.asarray(x, dtype=float)
    var_arr = np.var(arr, ddof=1) # delta degree of freedom
    s = np.std(arr, ddof=1)

    return{
        "variance" :  float(var_arr),
        "standard_deviation" : float(s)
    }