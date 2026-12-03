"""FitzHugh-Nagumo: phase planes (excitable vs. oscillatory) and the I-bifurcation diagram."""
import numpy as np
import matplotlib.pyplot as plt

from neurodyn import FitzHughNagumo, simulate, find_hopf, attractor_sweep, max_real_eig
from neurodyn.plotting import save, STABLE, UNSTABLE, CYCLE

fhn = FitzHughNagumo()
hopf = find_hopf(fhn, 0.0, 2.0)
print("FHN Hopf points:", [(round(h["I"], 4), round(h["V"], 4)) for h in hopf])

# ------------------------------------------------------------------ Figure 1 #
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
v = np.linspace(-2.5, 2.5, 400)
V, W = np.meshgrid(np.linspace(-2.5, 2.5, 30), np.linspace(-1.5, 2.5, 30))

for ax, I, title in zip(axes, (0.0, 0.5),
                        ("I = 0: excitable (stable rest state)", "I = 0.5: limit cycle (unstable focus)")):
    dV, dW = np.array(fhn.rhs(0, [V, W], I))
    ax.streamplot(V, W, dV, dW, color="0.8", density=1.3, linewidth=0.6, arrowsize=0.7)
    nv, nw = fhn.nullclines(v, I)
    ax.plot(v, nv, color="#e67e22", lw=2, label="v-nullcline")
    ax.plot(v, nw, color="#8e44ad", lw=2, label="w-nullcline")
    (ystar,) = fhn.fixed_points(I)
    stable = max_real_eig(fhn, I) < 0
    ax.plot(*ystar, "o", ms=9, mfc=STABLE if stable else "white", mec=STABLE if stable else UNSTABLE, mew=2,
            zorder=5, label="stable FP" if stable else "unstable FP")
    if I == 0.0:
        for dv, c, lab in ((0.5, "tab:green", "sub-threshold kick"), (1.0, "tab:red", "supra-threshold kick")):
            y0 = ystar + np.array([dv, 0.0])
            _, Y = simulate(fhn, I, 120, y0=y0)
            ax.plot(Y[:, 0], Y[:, 1], color=c, lw=1.8, label=lab)
            ax.plot(*y0, "x", color=c)
    else:
        _, Y = simulate(fhn, I, 400, y0=ystar + [0.05, 0.0])
        ax.plot(Y[:, 0], Y[:, 1], color="0.6", lw=1, label="transient")
        _, Yc = simulate(fhn, I, 200, y0=Y[-1])
        ax.plot(Yc[:, 0], Yc[:, 1], color=CYCLE, lw=2.2, label="limit cycle")
    ax.set(xlim=(-2.5, 2.5), ylim=(-1.5, 2.5), xlabel="v", title=title)
    ax.legend(loc="upper left", fontsize=8)
axes[0].set_ylabel("w")
fig.suptitle("FitzHugh–Nagumo phase plane  (a=0.7, b=0.8, ε=0.08)", y=1.0)
save(fig, "fhn_phase_planes.png")

# ------------------------------------------------------------------ Figure 2 #
I_grid = np.arange(0.0, 1.6001, 0.01)
fwd, _ = attractor_sweep(fhn, I_grid, t_trans=500, t_meas=300)

fp_v = np.array([fhn.fixed_points(I)[0][0] for I in I_grid])
unst = np.array([max_real_eig(fhn, I) > 0 for I in I_grid])

fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
a1.plot(I_grid[~unst], fp_v[~unst], ".", color=STABLE, ms=3, label="stable equilibrium")
a1.plot(I_grid[unst], fp_v[unst], ".", color=UNSTABLE, ms=3, label="unstable equilibrium")
osc = (fwd["vmax"] - fwd["vmin"]) > 0.05
a1.plot(I_grid[osc], fwd["vmax"][osc], "o", color=CYCLE, ms=3, label="limit cycle (max/min v)")
a1.plot(I_grid[osc], fwd["vmin"][osc], "o", color=CYCLE, ms=3)
for h in hopf:
    a1.axvline(h["I"], color="k", ls=":", lw=1)
    a1.annotate(f"Hopf\nI={h['I']:.3f}", (h["I"], h["V"]), xytext=(8, -28 if h["V"] < 0 else 22),
                textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6))
a1.set(ylabel="v", title="FitzHugh–Nagumo bifurcation diagram in the input current I")
a1.legend(loc="center left", fontsize=8)

period = np.where(fwd["freq"] > 0, 1.0 / np.where(fwd["freq"] > 0, fwd["freq"], 1), np.nan)
a2.plot(I_grid[osc], period[osc], ".-", color=CYCLE, ms=3)
a2.set(xlabel="I", ylabel="period (model time units)")
save(fig, "fhn_bifurcation.png")

# amplitude jump near the first Hopf (canard-like explosion)
amp = fwd["vmax"] - fwd["vmin"]
i_on = np.argmax(amp > 0.05)
print(f"first oscillating I = {I_grid[i_on]:.2f}, amplitude there = {amp[i_on]:.2f}; "
      f"max amplitude = {amp.max():.2f}")
for I in (0.30, 0.33, 0.34, 0.35, 0.40):
    k = np.argmin(np.abs(I_grid - I)); print(f"  I={I_grid[k]:.2f}: amplitude {amp[k]:.3f}")
