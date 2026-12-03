"""Hodgkin-Huxley: Hopf bifurcation, hysteresis (bistability) and the f-I curve.

Equilibria + eigenvalues come from linear stability analysis; limit cycles from
simulation-based continuation (sweep I up from rest, then down from the
spiking state).
"""
import numpy as np
import matplotlib.pyplot as plt

from neurodyn import HodgkinHuxley, find_hopf, equilibrium_stability, attractor_sweep, max_real_eig
from neurodyn.plotting import save, STABLE, UNSTABLE, CYCLE

hh = HodgkinHuxley()
(hopf,) = find_hopf(hh, 0.0, 30.0, n=600)
print(f"Hopf: I* = {hopf['I']:.3f} uA/cm^2, V* = {hopf['V']:.2f} mV, "
      f"omega = {hopf['omega']:.3f} rad/ms  ->  f = {1000 * hopf['omega'] / (2 * np.pi):.1f} Hz")

I_up = np.arange(0.0, 20.01, 0.25)
up, y_end = attractor_sweep(hh, I_up, t_trans=150, t_meas=150)
down, _ = attractor_sweep(hh, I_up[::-1], y0=y_end, t_trans=150, t_meas=150)

# fine downward sweep to pin down the lower end of the bistable window
_, y_cycle = attractor_sweep(hh, [12.0, 9.0, 7.0], y0=y_end, t_trans=150, t_meas=50)
I_fine_dn = np.arange(7.0, 5.999, -0.02)
fine, _ = attractor_sweep(hh, I_fine_dn, y0=y_cycle, t_trans=150, t_meas=150)
alive = (fine["vmax"] - fine["vmin"]) > 2.0
I_snlc = fine["I"][alive].min()
print(f"lowest I with sustained spiking (down sweep, step 0.02): {I_snlc:.2f}")

# equilibrium branch and its stability
I_fine = np.linspace(0, 20, 400)
Vstar = np.array([hh.fixed_points(I)[0][0] for I in I_fine])
unst = np.array([max_real_eig(hh, I) > 0 for I in I_fine])

fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 8), sharex=True)
a1.plot(I_fine[~unst], Vstar[~unst], ".", color=STABLE, ms=3, label="stable equilibrium")
a1.plot(I_fine[unst], Vstar[unst], ".", color=UNSTABLE, ms=3, label="unstable equilibrium")
for d, mk, lab, sh in ((up, "o", "limit cycle, I increasing", 0.0), (down, "s", "limit cycle, I decreasing", 0.0)):
    osc = (d["vmax"] - d["vmin"]) > 2.0
    fill = "none" if mk == "s" else CYCLE
    a1.plot(d["I"][osc], d["vmax"][osc], mk, mfc=fill, mec=CYCLE, ms=4)
    a1.plot(d["I"][osc], d["vmin"][osc], mk, mfc=fill, mec=CYCLE, ms=4,
            label=lab)
a1.axvline(hopf["I"], color="k", ls=":")
a1.annotate(f"Hopf, I = {hopf['I']:.2f}", (hopf["I"], hopf["V"]), xytext=(14, 55),
            textcoords="offset points", fontsize=9, arrowprops=dict(arrowstyle="-", lw=0.6))
a1.axvspan(I_snlc, hopf["I"], color="gold", alpha=0.18, label="bistable window")
a1.set(ylabel="V (mV)", title="Hodgkin–Huxley: bifurcation diagram and hysteresis")
a1.legend(fontsize=8, loc="center right")

a2.plot(up["I"], 1000 * up["freq"], "o-", color=CYCLE, ms=4, label="I increasing")
a2.plot(down["I"], 1000 * down["freq"], "s--", mfc="none", color=CYCLE, ms=5, label="I decreasing")
a2.axvline(hopf["I"], color="k", ls=":")
a2.set(xlabel="I (µA/cm²)", ylabel="firing rate (Hz)", title="f–I curve: Class II excitability (non-zero onset frequency)")
a2.legend(fontsize=8)
fig.tight_layout()
save(fig, "hh_bifurcation_fI.png")

# --- quantitative summary
f_up, f_dn = 1000 * up["freq"], 1000 * down["freq"][::-1]       # both indexed by I_up
spiking_down = np.where(f_dn > 0)[0]
onset_down = I_up[spiking_down[0]]
onset_up = I_up[np.where(f_up > 0)[0][0]]
print(f"upward sweep: first spiking at I = {onset_up:.2f}")
print(f"bistable window ~ [{I_snlc:.2f}, {hopf['I']:.2f}] (coarse down-sweep grid reached {onset_down:.2f})")
print(f"rate at onset (down sweep): {f_dn[spiking_down[0]]:.1f} Hz; at I=20: {f_up[-1]:.1f} Hz")
