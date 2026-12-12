import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    arr=[]
    
    # Write code here
    for i in x:
        if i >=0:
            arr.append(float(i))
        else:
            arr.append(alpha*i)

    return arr
        