import math

def elu(x: list, alpha: float = 1.0) -> list:
    """
    Returns ELU applied elementwise to the input values.
    """
    # Write code here
    output=[]
    for i in x:
        if i>0:
            output.append(float(i))

        else:
            output.append(alpha*(math.exp(i)-1))

    return output
            