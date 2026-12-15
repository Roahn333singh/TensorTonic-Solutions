import math

def selu(x: list) -> list:
    """
    Returns SELU values. Rounding to four decimal places is optional.
    """
    # Write code here
    arr=[]
    for i in x:
        if i >0:
            arr.append(1.0507*i)
        else:
            arr.append(1.0507*1.6733*(math.exp(i)-1))

    return arr
        