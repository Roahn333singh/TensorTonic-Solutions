import numpy as np


def gradient_check_product_chain(
    a: float,
    b: float,
    c: float,
    f: float,
    h: float,
) -> tuple[float, list, list, float]:
    """
    Returns loss, analytic gradients, numerical gradients, and maximum error.
    """
    a_f = float(a)
    b_f = float(b)
    c_f = float(c)
    f_f = float(f)
    h_f = float(h)

    def forward(x_a: float, x_b: float, x_c: float, x_f: float) -> float:
        e_local = x_a * x_b + x_c
        return float(e_local * x_f)

    e = a_f * b_f + c_f
    loss = float(e * f_f)

    # Analytic gradients in (a, b, c, f) order
    dl_a = float(f_f * b_f)
    dl_b = float(f_f * a_f)
    dl_c = float(f_f)
    dl_f = float(e)
    analytic_grads = [dl_a, dl_b, dl_c, dl_f]

    # Forward-difference numerical gradients using the exact graph forward pass
    n_dl_a = float((forward(a_f + h_f, b_f, c_f, f_f) - loss) / h_f)
    n_dl_b = float((forward(a_f, b_f + h_f, c_f, f_f) - loss) / h_f)
    n_dl_c = float((forward(a_f, b_f, c_f + h_f, f_f) - loss) / h_f)
    n_dl_f = float((forward(a_f, b_f, c_f, f_f + h_f) - loss) / h_f)
    numerical_grads = [n_dl_a, n_dl_b, n_dl_c, n_dl_f]

    max_error = float(
        np.max(np.abs(np.array(analytic_grads, dtype=np.float64) - np.array(numerical_grads, dtype=np.float64)))
    )

    return (loss, analytic_grads, numerical_grads, max_error)