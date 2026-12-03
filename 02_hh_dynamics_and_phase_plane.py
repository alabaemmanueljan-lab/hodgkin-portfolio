"""Hodgkin-Huxley: threshold/all-or-none behaviour, gating variables, V-n phase plane."""
import numpy as np
import matplotlib.pyplot as plt

from neurodyn import HodgkinHuxley, simulate, spike_times
from neurodyn.plotting import save, STABLE, UNSTABLE, CYCLE

hh = HodgkinHuxley()
y_rest = hh.initial_state()

# ------------------------------------------------------------------ Figure 1 #
# (a) all-or-none: instantaneous depolarising kicks of increasing size
fig = plt.figure(figsize=(11, 7.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
ax = fig.add_subplot(gs[0, 0])
kicks = (3, 6, 8, 10, 15, 30)
cmap = plt.cm.viridis(np.linspace(0, 0.9, len(kicks)))
for dV, c in zip(kicks, cmap):
    y = y_rest.copy(); y[0] += dV
    t, Y = simulate(hh, 0.0, 25, y0=y)
    ax.plot(t, Y[:, 0], color=c, label=f"+{dV} mV")
ax.set(xlabel="t (ms)", ylabel="V (mV)", title="All-or-none: instantaneous depolarisation from rest")
ax.legend(ncol=2, fontsize=8)

# (b) spike train and gating variables under a 10 uA/cm^2 current step (above firing threshold ~6.3)
I_step = lambda t: 10.0 if t >= 5.0 else 0.0
t, Y = simulate(hh, I_step, 60, max_step=0.25)
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(t, Y[:, 0], "k", lw=1.2)
ax2.set(xlabel="t (ms)", ylabel="V (mV)", title="Repetitive firing, I = 10 µA/cm² switched on at t = 5 ms")
ax3 = ax2.twinx(); ax3.grid(False)
for k, lab, c in ((1, "n", "tab:blue"), (2, "m", "tab:red"), (3, "h", "tab:green")):
    ax3.plot(t, Y[:, k], color=c, lw=1, alpha=0.8, label=lab)
ax3.set_ylabel("gating variable"); ax3.legend(loc="center right", fontsize=8, frameon=True, framealpha=0.9)

# (c) reduced V-n phase plane with nullclines + projected full trajectory
ax4 = fig.add_subplot(gs[1, :])
Vg, ng = np.meshgrid(np.linspace(-85, 55, 400), np.linspace(0.0, 1.0, 400))
for I, col, ls in ((0.0, STABLE, "-"), (10.0, UNSTABLE, "--")):
    dV, dn = hh.rhs_reduced(Vg, ng, I)
    ax4.contour(Vg, ng, dV, levels=[0], colors=[col], linestyles=ls, linewidths=2)
    if I == 0.0:
        ax4.contour(Vg, ng, dn, levels=[0], colors=["tab:purple"], linewidths=2)
ax4.plot([], [], color=STABLE, lw=2, label="V-nullcline, I = 0")
ax4.plot([], [], color=UNSTABLE, lw=2, ls="--", label="V-nullcline, I = 10")
ax4.plot([], [], color="tab:purple", lw=2, label="n-nullcline")
# full 4D trajectory (projected) for I = 10
_, Yc = simulate(hh, 10.0, 200, y0=y_rest, max_step=0.25)
ax4.plot(Yc[2000:, 0], Yc[2000:, 1], color=CYCLE, lw=1.6, label="full-model limit cycle (projected)")
ax4.plot(y_rest[0], y_rest[1], "o", color=STABLE, ms=8, label="rest (I = 0)")
ax4.set(xlim=(-85, 55), ylim=(0.2, 0.9), xlabel="V (mV)", ylabel="n",
        title="V–n phase plane: reduced-model nullclines (m = m∞(V), h = 0.89 − 1.1 n) and the full-model cycle")
ax4.legend(fontsize=8, loc="upper left", ncol=2)
fig.tight_layout()
save(fig, "hh_dynamics.png")

# threshold estimate from the all-or-none experiment
lo, hi = 0.0, 30.0
for _ in range(30):
    mid = (lo + hi) / 2
    y = y_rest.copy(); y[0] += mid
    _, Yk = simulate(hh, 0.0, 25, y0=y)
    lo, hi = (mid, hi) if Yk[:, 0].max() < 0 else (lo, mid)
print(f"HH voltage-kick threshold: {y_rest[0] + hi:.2f} mV (kick of {hi:.2f} mV from rest)")
print("spike peak at I=10:", Y[:, 0].max().round(1), "mV; spikes in 60 ms:", len(spike_times(t, Y[:, 0], 0.0)))
