"""Model-agnostic tools: simulation, spike statistics, linear stability,
Hopf-point detection and attractor sweeps (a poor man's continuation)."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


# ---------------------------------------------------------------- simulation #
def simulate(model, I, t_end, y0=None, dt=None, t0=0.0, method="LSODA",
             rtol=1e-8, atol=1e-10, max_step=np.inf):
    """Integrate with SciPy.  Returns (t, Y) with Y of shape (len(t), dim).

    For discontinuous inputs (current steps) pass a modest ``max_step`` so the
    adaptive solver cannot step over the discontinuity.
    """
    y0 = model.initial_state() if y0 is None else np.asarray(y0, float)
    dt = dt or model.default_dt
    t_eval = np.minimum(np.arange(t0, t_end + 1e-9, dt), t_end)  # guard fp overshoot
    sol = solve_ivp(model.rhs, (t0, t_end), y0, t_eval=t_eval, args=(I,),
                    method=method, rtol=rtol, atol=atol, max_step=max_step)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y.T


# ------------------------------------------------------------------- spikes #
def spike_times(t, v, threshold):
    """Upward threshold crossings, linearly interpolated."""
    idx = np.where((v[:-1] < threshold) & (v[1:] >= threshold))[0]
    frac = (threshold - v[idx]) / (v[idx + 1] - v[idx])
    return t[idx] + frac * (t[idx + 1] - t[idx])


def mean_frequency(spikes):
    """Mean firing frequency (per model time unit) from spike times."""
    if len(spikes) < 2:
        return 0.0
    return (len(spikes) - 1) / (spikes[-1] - spikes[0])


# ------------------------------------------------------------ linear theory #
def jacobian(model, y, I=0.0):
    """Jacobian at ``y``: analytic if the model provides one, else central FD."""
    if hasattr(model, "jacobian"):
        return model.jacobian(y, I)
    y = np.asarray(y, float)
    J = np.empty((len(y), len(y)))
    for j in range(len(y)):
        h = 1e-6 * max(1.0, abs(y[j]))
        yp, ym = y.copy(), y.copy()
        yp[j] += h
        ym[j] -= h
        J[:, j] = (np.asarray(model.rhs(0.0, yp, I)) - np.asarray(model.rhs(0.0, ym, I))) / (2 * h)
    return J


def equilibrium_stability(model, I):
    """[(y*, eigenvalues)] for every equilibrium at constant input I."""
    return [(y, np.linalg.eigvals(jacobian(model, y, I))) for y in model.fixed_points(I)]


def max_real_eig(model, I):
    """Largest real part of the Jacobian spectrum at the (unique) equilibrium."""
    pts = equilibrium_stability(model, I)
    return max(ev.real.max() for _, ev in pts)


def find_hopf(model, I_lo, I_hi, n=2000):
    """Locate Hopf bifurcations: sign changes of max Re(lambda) with a complex pair.

    Returns a list of dicts: I, V (equilibrium voltage), omega (imag. part).
    """
    grid = np.linspace(I_lo, I_hi, n)
    g = np.array([max_real_eig(model, I) for I in grid])
    out = []
    for i in np.where(np.sign(g[:-1]) * np.sign(g[1:]) < 0)[0]:
        I_c = brentq(lambda I: max_real_eig(model, I), grid[i], grid[i + 1], xtol=1e-12)
        y, ev = equilibrium_stability(model, I_c)[0]
        omega = np.abs(ev.imag).max()
        if omega > 1e-6:                 # complex pair -> Hopf (else saddle-node)
            out.append({"I": I_c, "V": y[0], "omega": omega})
    return out


# ------------------------------------------------------- attractor sweeps #
def attractor_sweep(model, I_values, y0=None, t_trans=200.0, t_meas=200.0, dt=None):
    """Numerical continuation in I by *simulation*.

    At each I the previous end state is used as the initial condition, so
    sweeping up then down exposes hysteresis (coexisting attractors).
    Returns dict(I, vmax, vmin, freq) and the final state for chaining sweeps.
    """
    y = model.initial_state() if y0 is None else np.asarray(y0, float)
    res = {k: [] for k in ("I", "vmax", "vmin", "freq")}
    for I in I_values:
        _, Y = simulate(model, I, t_trans, y0=y, dt=dt)
        t, Y = simulate(model, I, t_meas, y0=Y[-1], dt=dt)
        y = Y[-1]
        v = Y[:, 0]
        res["I"].append(I)
        res["vmax"].append(v.max())
        res["vmin"].append(v.min())
        res["freq"].append(mean_frequency(spike_times(t, v, model.spike_threshold)))
    return {k: np.array(v) for k, v in res.items()}, y
