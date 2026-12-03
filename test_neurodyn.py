import numpy as np
import pytest

from neurodyn import (FitzHughNagumo, HodgkinHuxley, find_hopf, rk4, simulate,
                      spike_times, equilibrium_stability)


def test_hh_rest_state():
    hh = HodgkinHuxley()
    (y,) = hh.fixed_points(0.0)
    assert y[0] == pytest.approx(-65.0, abs=0.05)
    assert np.allclose(hh.rhs(0.0, y, 0.0), 0.0, atol=1e-8)


def test_fhn_fixed_point_is_equilibrium():
    fhn = FitzHughNagumo()
    for I in (0.0, 0.5, 1.0):
        for y in fhn.fixed_points(I):
            assert np.allclose(fhn.rhs(0.0, y, I), 0.0, atol=1e-10)


def test_fhn_hopf_matches_analytic_trace_condition():
    # trace J = 1 - v*^2 - eps*b = 0  ->  v* = -/+ sqrt(1 - eps*b)
    fhn = FitzHughNagumo()
    P = fhn.p
    v_star = np.sqrt(1 - P.eps * P.b)
    hopf = find_hopf(fhn, 0.0, 2.0)
    assert len(hopf) == 2
    assert hopf[0]["V"] == pytest.approx(-v_star, abs=1e-6)
    assert hopf[1]["V"] == pytest.approx(+v_star, abs=1e-6)
    I_of_v = lambda v: -(v - v**3 / 3 - (v + P.a) / P.b)   # equilibrium relation
    assert hopf[0]["I"] == pytest.approx(I_of_v(-v_star), abs=1e-6)


def test_hh_hopf_location():
    (h,) = find_hopf(HodgkinHuxley(), 0.0, 30.0, n=300)
    assert h["I"] == pytest.approx(9.78, abs=0.05)      # literature value


def test_hh_stable_below_unstable_above_hopf():
    hh = HodgkinHuxley()
    for I, stable in ((5.0, True), (12.0, False)):
        ((_, ev),) = equilibrium_stability(hh, I)
        assert (ev.real.max() < 0) == stable


def test_hh_all_or_none_threshold():
    hh = HodgkinHuxley()
    y0 = hh.initial_state()
    peaks = []
    for dV in (2.0, 5.0, 15.0, 30.0):                 # instantaneous depolarisation
        y = y0.copy(); y[0] += dV
        t, Y = simulate(hh, 0.0, 30.0, y0=y)
        peaks.append(Y[:, 0].max())
    assert peaks[0] < -50 and peaks[1] < -50          # sub-threshold: decays
    assert peaks[2] > 20 and peaks[3] > 20            # supra-threshold: spike
    assert abs(peaks[3] - peaks[2]) < 5               # amplitude ~ independent of kick


def test_rk4_is_fourth_order():
    fhn = FitzHughNagumo()
    y0, T, I = np.array([-1.0, -0.5]), 20.0, 0.5
    _, Y_ref = simulate(fhn, I, T, y0=y0, dt=0.01, rtol=1e-12, atol=1e-13)
    errs = []
    for dt in (0.1, 0.05):
        t = np.arange(0, T + 1e-9, dt)
        errs.append(np.abs(rk4(fhn.rhs, y0, t, args=(I,))[-1] - Y_ref[-1]).max())
    assert 3.5 < np.log2(errs[0] / errs[1]) < 4.5


def test_rk4_hh_spike_count_matches_scipy():
    hh = HodgkinHuxley()
    t = np.arange(0, 100, 0.01)
    Y = rk4(hh.rhs, hh.initial_state(), t, args=(15.0,))
    ts, Ys = simulate(hh, 15.0, 99.99, dt=0.01)
    assert len(spike_times(t, Y[:, 0], 0.0)) == len(spike_times(ts, Ys[:, 0], 0.0))
