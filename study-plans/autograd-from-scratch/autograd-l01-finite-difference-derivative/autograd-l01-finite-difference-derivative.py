import numpy as np

def finite_difference_derivative(coefficients: list, x: float, h: float) -> tuple[float, float, float]:
    """
    Returns the value at x, the value at x plus h, and the estimated slope.
    """
    coefficients_=coefficients[::-1]
    def output(g):
        degree=len(coefficients)-1
        x_=0
        for i in range(len(coefficients_)):
            if degree>=0:
                x_+=coefficients_[i]*(g**degree)
                degree=degree -1 

        return x_
        
    fx=output(x)
    fxh=output(x+h)

    slope=(fxh-fx)/h
    


    return (fx,fxh,slope)
        
        
