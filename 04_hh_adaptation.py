"""Spike-frequency adaptation in Hodgkin-Huxley via a slow M-type K+ current.

Adds  I_M = gM * p * (V - EK),  dp/dt = (p_inf(V) - p) / tau_p(V)  (tau ~ 100-250 ms).
Shows (i) graded adaptation to a tonic steady state, (ii) *bursting* for stronger
g_M / weaker drive -- the slow gate p drags the effective input back and forth across the
bistable window (saddle-node of cycles <-> Hopf) found in script 03, and
(iii) initial vs. steady-state f-I curves.
"""
import numpy as np
import matplotlib.pyplot as plt

from neurodyn import HodgkinHuxley, simulate, spike_times
from neurodyn.plotting import save

T_ON, T_END = 100.0, 2100.0


def run(gM, I0):
    hh = HodgkinHuxley(gM=gM)
    step = lambda t: I0 if t >= T_ON else 0.0
    t, Y = simulate(hh, step, T_END, dt=0.05, max_step=0.25)
    sp = spike_times(t, Y[:, 0], 0.0)
    return t, Y, sp[sp > T_ON]


def rates(sp):
    isi = np.diff(sp)
    return sp[1:], 1000.0 / isi                      # (time of 2nd spike of each pair, Hz)


fig, ax = plt.subplots(2, 2, figsize=(11.5, 8))

# (a) membrane potential with and without M-current
t0, Y0, _ = run(0.0, 20.0)
t1, Y1, _ = run(1.0, 20.0)
a = ax[0, 0]
a.plot(t0, Y0[:, 0] + 120, color="0.5", lw=0.6)
a.plot(t1, Y1[:, 0], color="tab:blue", lw=0.6)
a.text(5, -65 + 120 + 8, "g_M = 0", color="0.4", fontsize=9)
a.text(5, -65 + 8, "g_M = 1", color="tab:blue", fontsize=9)
a.set(xlim=(0, 700), yticks=[], xlabel="t (ms)",
      title="I = 20 µA/cm² step at t = 100 ms (traces offset)")

# (b) instantaneous rate vs time
b = ax[0, 1]
table = []
for gM, c in ((0.0, "0.5"), (0.5, "tab:orange"), (1.0, "tab:blue"), (1.5, "tab:red")):
    t, Y, sp = run(gM, 20.0)
    ts, f = rates(sp)
    b.plot(ts - T_ON, f, ".", ms=3, color=c, label=f"g_M = {gM}")
    table.append((gM, f[0], f[-3:].mean(), len(sp), sp[-1]))
t, Y, sp = run(0.5, 12.0)
ts, f = rates(sp)
b.plot(ts - T_ON, f, "x", ms=4, color="tab:green", label="g_M = 0.5, I = 12")
b.set(xlabel="time since step (ms)", ylabel="instantaneous rate 1/ISI (Hz)", ylim=(40, 95),
      title="Rate adaptation (I = 20, g_M ≤ 1) and bursting (g_M = 1.5; I = 12, g_M = 0.5)")
b.legend(fontsize=8, loc="lower left")

# (c) M-current gate p(t)
c_ = ax[1, 0]
for gM, col in ((0.5, "tab:orange"), (1.0, "tab:blue"), (1.5, "tab:red")):
    t, Y, sp = run(gM, 20.0)
    c_.plot(t - T_ON, Y[:, 4], color=col, label=f"g_M = {gM}")
c_.set(xlim=(-100, 2000), xlabel="time since step (ms)", ylabel="p (M-current gate)",
       title="Slow M-current activation builds up during firing")
c_.legend(fontsize=8)

# (d) initial vs steady-state f-I
def classify_late(sp):
    """Late-window (last 1 s) behaviour: ('tonic', rate) | ('bursting', mean rate) | ('silent', 0)."""
    late = sp[sp > T_END - 1000]
    if len(late) < 2:
        return "silent", 0.0
    isi = np.diff(late)
    covers_window = (late[0] - (T_END - 1000) < 60) and (T_END - late[-1] < 60)
    if covers_window and isi.max() < 1.5 * isi.min():
        return "tonic", 1000.0 / isi.mean()
    return "bursting", len(late) / 1.0             # intermittent firing: spikes per second

d = ax[1, 1]
I_list = np.arange(10.0, 30.1, 2.5)
f_init, late, f_ctrl = [], [], []
for I0 in I_list:
    _, _, sp = run(1.0, I0)
    isi = np.diff(sp)
    f_init.append(1000 / isi[0] if len(isi) else 0.0)
    late.append(classify_late(sp))
    _, _, sp0 = run(0.0, I0)
    f_ctrl.append(1000 / np.diff(sp0)[-3:].mean())
late_kind = np.array([k for k, _ in late]); late_f = np.array([f for _, f in late])
d.plot(I_list, f_ctrl, "k--", label="g_M = 0 (no adaptation)")
d.plot(I_list, f_init, "o-", color="tab:blue", label="g_M = 1: initial rate (first ISI)")
tonic = late_kind == "tonic"
d.plot(I_list[tonic], late_f[tonic], "s-", color="tab:red", label="g_M = 1: steady-state rate (tonic)")
burst = late_kind == "bursting"
d.plot(I_list[burst], late_f[burst], "^", mfc="none", mec="tab:purple", ms=9, mew=1.5, label="g_M = 1: bursting (mean rate)")
sil = late_kind == "silent"
d.plot(I_list[sil], late_f[sil], "x", color="tab:red", ms=8, label="g_M = 1: no spikes in last 1 s")
d.set(xlabel="I (µA/cm²)", ylabel="rate (Hz)", title="Initial vs. steady-state f–I curve")
d.legend(fontsize=8, loc="lower right")
fig.tight_layout()
save(fig, "hh_adaptation.png")

print("I = 20: gM, first-ISI rate, late rate (Hz), #spikes, last spike (ms after step)")
for r in table:
    print("  gM=%.1f  f0=%.1f  f_late=%.1f  adaptation ratio f0/f_late=%.2f  spikes=%d" % (r[0], r[1], r[2], r[1] / r[2], r[3]))

def burst_stats(sp, gap=60.0):
    """Split spike train into bursts at ISIs > gap (ms)."""
    br = np.split(sp, np.where(np.diff(sp) > gap)[0] + 1)
    starts = np.array([b[0] for b in br]); sizes = np.array([len(b) for b in br])
    return starts, sizes

for gM, I0 in ((1.5, 20.0), (0.5, 12.0)):
    _, _, sp = run(gM, I0)
    st, sz = burst_stats(sp)
    print(f"gM={gM}, I={I0}: {len(st)} bursts, spikes/burst={sz.tolist()}, "
          f"burst starts (ms after step)={np.round(st - T_ON).astype(int).tolist()}")
for I0, (kind, f), f0 in zip(I_list, late, f_init):
    print(f"gM=1, I={I0:4.1f}: initial {f0:5.1f} Hz | late: {kind:8s} {f:5.1f} Hz")
