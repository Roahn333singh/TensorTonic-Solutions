def scalar_expression_partials(a: float, b: float, c: float, h: float) -> tuple[float, float, float, float]:
    """
    Returns the expression value and numerical partials for a, b, and c.
    """

    # d(a,b,c)=ab+c.
    exp=(((a*b)+c))
    der_a=((((a+h)*b)+c)-((a*b)+c))/h
    der_b=(((a*(b+h))+c)-((a*b)+c))/h
    der_c=((a*b+(c+h))-((a*b)+c))/h

    return (exp,der_a,der_b,der_c)