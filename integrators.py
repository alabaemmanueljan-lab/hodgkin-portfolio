"""A minimal fixed-step RK4 integrator.

Used (i) as an independent check of the SciPy results and (ii) in the
convergence test, so the portfolio shows both "from scratch" numerics and
production-grade adaptive solvers.
"""
import numpy as np


def rk4(f, y0, t, args=()):
    """Integrate dy/dt = f(t, y, *args) on the (uniform) time grid ``t``."""
    t = np.asarray(t, dtype=float)
    y = np.empty((len(t), len(y0)))
    y[0] = y0
    for i in range(len(t) - 1):
        h = t[i + 1] - t[i]
        ti, yi = t[i], y[i]
        k1 = np.asarray(f(ti, yi, *args))
        k2 = np.asarray(f(ti + h / 2, yi + h / 2 * k1, *args))
        k3 = np.asarray(f(ti + h / 2, yi + h / 2 * k2, *args))
        k4 = np.asarray(f(ti + h, yi + h * k3, *args))
        y[i + 1] = yi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y
