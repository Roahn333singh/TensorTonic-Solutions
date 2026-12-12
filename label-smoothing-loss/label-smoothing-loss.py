import math
import numpy as np
def label_smoothing_loss(predictions: list, target: int, epsilon: float) -> float:
    """
    Returns cross-entropy loss for the smoothed target distribution.
    """
    # Write code here
    arr=[]
    k=len(predictions)
    for i in range(k):
        if i==target:
            qi=(1-epsilon) + (epsilon/k)
            arr.append(qi)

        else:
            arr.append(epsilon/k)

    p=np.array(predictions)
    q=np.array(arr)
    L=-(sum(q * np.log(p)))

    return L

    
            