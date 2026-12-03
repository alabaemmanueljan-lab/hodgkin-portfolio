"""Neuron models written from scratch.

* ``HodgkinHuxley``  : 4D conductance-based model (V, n, m, h) plus an optional
  slow M-type K+ current (gating variable p) for spike-frequency adaptation.
  Units: mV, ms, uA/cm^2, mS/cm^2, uF/cm^2.  Modern convention (rest ~ -65 mV).
* ``FitzHughNagumo`` : 2D relaxation-oscillator reduction (dimensionless).

Both classes expose the same small interface so the analysis code is
model-agnostic:

    rhs(t, y, I)         vector field (I may be a float or a callable I(t))
    fixed_points(I)      list of equilibria (state vectors) at constant I
    initial_state()      a sensible starting state (the resting state)
    spike_threshold      voltage-like threshold used for spike detection
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _current(I, t):
    """Allow the input to be a constant or a function of time."""
    return I(t) if callable(I) else I


def vtrap(x, y):
    """x / (1 - exp(-x / y)) with the removable singularity at x = 0 handled."""
    x = np.asarray(x, dtype=float)
    small = np.abs(x / y) < 1e-6
    safe = np.where(small, 1.0, x)
    out = np.where(small, y, safe / (-np.expm1(-safe / y)))
    return out if out.ndim else float(out)


# --------------------------------------------------------------------------- #
# Hodgkin-Huxley (+ optional M-current)
# --------------------------------------------------------------------------- #
@dataclass
class HHParams:
    C: float = 1.0          # membrane capacitance        [uF/cm^2]
    gNa: float = 120.0      # max Na+ conductance         [mS/cm^2]
    gK: float = 36.0        # max delayed-rectifier K+    [mS/cm^2]
    gL: float = 0.3         # leak                        [mS/cm^2]
    ENa: float = 50.0       # reversal potentials         [mV]
    EK: float = -77.0
    EL: float = -54.387
    gM: float = 0.0         # max M-current conductance   [mS/cm^2] (0 = classic HH)
    tau_p_max: float = 1000.0  # M-current time-constant scale [ms]


class HodgkinHuxley:
    name = "Hodgkin-Huxley"
    dim = 5                 # (V, n, m, h, p); p decouples when gM = 0
    spike_threshold = 0.0   # mV
    default_dt = 0.02       # ms, output sampling
    state_labels = ("V", "n", "m", "h", "p")

    def __init__(self, params: HHParams | None = None, **kwargs):
        self.p = params if params is not None else HHParams(**kwargs)

    # ---- gating kinetics ------------------------------------------------- #
    @staticmethod
    def alpha_beta(V):
        an = 0.01 * vtrap(V + 55.0, 10.0)
        bn = 0.125 * np.exp(-(V + 65.0) / 80.0)
        am = 0.1 * vtrap(V + 40.0, 10.0)
        bm = 4.0 * np.exp(-(V + 65.0) / 18.0)
        ah = 0.07 * np.exp(-(V + 65.0) / 20.0)
        bh = 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))
        return an, bn, am, bm, ah, bh

    def steady_states(self, V):
        an, bn, am, bm, ah, bh = self.alpha_beta(V)
        return an / (an + bn), am / (am + bm), ah / (ah + bh), self.p_inf(V)

    @staticmethod
    def p_inf(V):
        return 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))

    def tau_p(self, V):
        return self.p.tau_p_max / (3.3 * np.exp((V + 35.0) / 20.0) + np.exp(-(V + 35.0) / 20.0))

    # ---- currents --------------------------------------------------------- #
    def ionic_current(self, V, n, m, h, p):
        P = self.p
        return (P.gNa * m**3 * h * (V - P.ENa)
                + P.gK * n**4 * (V - P.EK)
                + P.gL * (V - P.EL)
                + P.gM * p * (V - P.EK))

    # ---- vector fields ---------------------------------------------------- #
    def rhs(self, t, y, I=0.0):
        V, n, m, h, p = y
        an, bn, am, bm, ah, bh = self.alpha_beta(V)
        dV = (_current(I, t) - self.ionic_current(V, n, m, h, p)) / self.p.C
        dn = an * (1.0 - n) - bn * n
        dm = am * (1.0 - m) - bm * m
        dh = ah * (1.0 - h) - bh * h
        dp = (self.p_inf(V) - p) / self.tau_p(V)
        return [dV, dn, dm, dh, dp]

    def rhs_reduced(self, V, n, I=0.0):
        """2D (V, n) reduction: m = m_inf(V) (fast), h = 0.89 - 1.1 n (Rinzel).

        Used only for phase-plane visualisation; all quantitative results use
        the full model.  Works on arrays.
        """
        _, m, _, _ = self.steady_states(V)
        h = 0.89 - 1.1 * n
        an, bn, *_ = self.alpha_beta(V)
        dV = (I - self.ionic_current(V, n, m, h, 0.0)) / self.p.C
        dn = an * (1.0 - n) - bn * n
        return dV, dn

    # ---- equilibria ------------------------------------------------------- #
    def _balance(self, V, I):
        n, m, h, p = self.steady_states(V)
        return I - self.ionic_current(V, n, m, h, p)

    def fixed_points(self, I=0.0, vmin=-100.0, vmax=80.0):
        from scipy.optimize import brentq

        grid = np.linspace(vmin, vmax, 3601)
        f = self._balance(grid, I)
        roots = []
        for i in np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]:
            roots.append(brentq(self._balance, grid[i], grid[i + 1], args=(I,), xtol=1e-12))
        return [self.state_at(V) for V in roots]

    def state_at(self, V):
        n, m, h, p = self.steady_states(V)
        return np.array([V, n, m, h, p])

    def initial_state(self, V=-65.0):
        return self.state_at(V)


# --------------------------------------------------------------------------- #
# FitzHugh-Nagumo
# --------------------------------------------------------------------------- #
@dataclass
class FHNParams:
    a: float = 0.7
    b: float = 0.8
    eps: float = 0.08


class FitzHughNagumo:
    """dv/dt = v - v^3/3 - w + I ;   dw/dt = eps (v + a - b w)."""

    name = "FitzHugh-Nagumo"
    dim = 2
    spike_threshold = 0.0
    default_dt = 0.05
    state_labels = ("v", "w")

    def __init__(self, params: FHNParams | None = None, **kwargs):
        self.p = params if params is not None else FHNParams(**kwargs)

    def rhs(self, t, y, I=0.0):
        v, w = y
        P = self.p
        return [v - v**3 / 3.0 - w + _current(I, t), P.eps * (v + P.a - P.b * w)]

    def jacobian(self, y, I=0.0):
        v, _ = y
        P = self.p
        return np.array([[1.0 - v**2, -1.0], [P.eps, -P.eps * P.b]])

    def nullclines(self, v, I=0.0):
        P = self.p
        return v - v**3 / 3.0 + I, (v + P.a) / P.b      # (v-nullcline, w-nullcline)

    def fixed_points(self, I=0.0):
        P = self.p
        # v - v^3/3 - (v + a)/b + I = 0
        roots = np.roots([-1.0 / 3.0, 0.0, 1.0 - 1.0 / P.b, I - P.a / P.b])
        vs = np.sort(roots[np.abs(roots.imag) < 1e-9].real)
        return [np.array([v, (v + P.a) / P.b]) for v in vs]

    def initial_state(self):
        return self.fixed_points(0.0)[0]
