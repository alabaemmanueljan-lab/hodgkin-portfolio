# neurodyn — Dynamical Systems & Single-Neuron Modeling

Hodgkin–Huxley (HH) and FitzHugh–Nagumo (FHN) neuron models implemented from scratch
in Python (NumPy/SciPy), analysed with the tools of dynamical systems theory:
phase planes, linear stability, Hopf and saddle-node-of-cycles bifurcations,
hysteresis, f–I curves, and spike-frequency adaptation / bursting.

Everything is reproducible with one command (`./run_all.sh`); every number quoted
below is printed by the scripts, and the key ones are asserted in `tests/`.

![HH bifurcation](figures/hh_bifurcation_fI.png)

## Models

**FitzHugh–Nagumo** (dimensionless, `a=0.7, b=0.8, ε=0.08`)

```
dv/dt = v − v³/3 − w + I
dw/dt = ε (v + a − b w)
```

**Hodgkin–Huxley** (mV, ms, µA/cm²; rest ≈ −65 mV)

```
C dV/dt = I − g_Na m³h (V−E_Na) − g_K n⁴ (V−E_K) − g_L (V−E_L) − g_M p (V−E_K)
dx/dt   = α_x(V)(1−x) − β_x(V) x ,   x ∈ {n, m, h}
dp/dt   = (p∞(V) − p) / τ_p(V)             # slow M-current; g_M = 0 is classic HH
```

## What is implemented

| Module | Contents |
|---|---|
| `neurodyn/models.py` | HH (+ optional M-current) and FHN vector fields, analytic FHN Jacobian/nullclines, equilibrium finders, Rinzel 2D reduction of HH for phase-plane plots |
| `neurodyn/analysis.py` | `solve_ivp` wrapper, spike detection (interpolated threshold crossings), Jacobian (analytic or finite-difference), eigenvalue-based stability, **Hopf-point detection** (`brentq` on max Re λ), **simulation-based continuation** sweeps up/down in I |
| `neurodyn/integrators.py` | Hand-written fixed-step RK4, used as an independent numerical check |
| `scripts/01…04` | The four analyses/figures below |
| `tests/` | Equilibria, analytic Hopf check, all-or-none threshold, RK4 order of convergence, RK4 vs. SciPy |

## Results

### 1. FitzHugh–Nagumo: phase plane and Hopf bifurcations

![FHN phase planes](figures/fhn_phase_planes.png)

* At `I = 0` the equilibrium is a stable focus. A sub-threshold kick decays directly;
  a supra-threshold kick is carried around the cubic nullcline in a large excursion (excitability).
* Two Hopf bifurcations at **I = 0.3313** and **I = 1.4187**, with equilibrium at
  `v* = ∓0.9675`. This matches the analytic condition `tr J = 1 − v*² − εb = 0 ⇒ v* = ±√(1−εb)`
  (verified in `test_fhn_hopf_matches_analytic_trace_condition`).
* Just above the first Hopf point the oscillation amplitude jumps from ≈0 (I = 0.33)
  to ≈3.8 (I = 0.34): the abrupt growth characteristic of a **canard explosion** at small ε.
  Period varies between ≈36 and ≈49 time units across the oscillatory window.

![FHN bifurcation](figures/fhn_bifurcation.png)

### 2. Hodgkin–Huxley: threshold, phase plane, Class II excitability

![HH dynamics](figures/hh_dynamics.png)

* All-or-none spikes: voltage kicks from rest below ≈ **−58.5 mV** (+6.5 mV) decay; larger ones
  produce a spike of ≈40 mV peak independent of kick size.
* The 2D `(V, n)` reduction (`m = m∞(V)`, `h = 0.89 − 1.1n`) reproduces the geometry of the
  full-model limit cycle (green, the full 4D trajectory projected).

![HH bifurcation](figures/hh_bifurcation_fI.png)

* **Hopf bifurcation at I\* = 9.775 µA/cm²** (V\* = −59.65 mV, ω = 0.586 rad/ms), from the
  eigenvalues of the Jacobian at the equilibrium.
* **Hysteresis / bistability**: sweeping I *down* from the spiking state, sustained spiking
  persists to **I ≈ 6.26 µA/cm²**, well below the Hopf point. In the window
  **[6.26, 9.78]** a stable rest state and a stable limit cycle coexist. This is
  consistent with a subcritical Hopf bifurcation plus a saddle-node of limit cycles
  (I did not compute the first Lyapunov coefficient; the claim rests on the
  up/down sweeps and the stability of the equilibrium).
* **Class II excitability**: at the lower end of the window the firing rate is already
  ≈ 55 Hz (≈ 68 Hz at I = 10), i.e. no arbitrarily low firing rates.

### 3. Adaptation and bursting from a slow M-current

![HH adaptation](figures/hh_adaptation.png)

* **Graded adaptation (I = 20):** with `g_M = 1` the rate falls from 77.4 Hz (first ISI) to
  62.7 Hz (steady state) — a ratio of 1.23 — settling over roughly 300 ms as `p` builds up.
  Without the M-current there is no adaptation (82.9 → 86.5 Hz, a slight speed-up).
* **Bursting emerges for stronger `g_M` / weaker drive.** Because HH is bistable (above),
  the slowly accumulating M-current pushes the effective drive below the saddle-node of cycles
  and spiking terminates; `p` then decays until rest loses stability and spiking restarts.
  Measured: `g_M = 1.5, I = 20` gives regular bursts of **7 spikes every ≈ 448 ms**;
  `g_M = 1, I = 15` gives 7-spike bursts every ≈ 760 ms (checked over 4 s).
  This is the *slow–fast / hysteresis-loop* mechanism of square-wave bursting, and it is a
  direct consequence of the bistable window found in section 2.
* Initial vs. steady-state f–I curves are in the bottom-right panel (tonic, bursting
  and non-firing outcomes are classified separately).

## Numerical notes

* Integration: `scipy.integrate.solve_ivp` with LSODA, `rtol=1e-8`, `atol=1e-10`.
  A modest `max_step` is used for current steps so the solver cannot step over the discontinuity.
* `x / (1 − e^{−x/y})` rate functions have a removable singularity; handled in `vtrap`.
* Bifurcation sweeps are *simulation-based* continuation (previous end state as initial condition),
  which finds stable branches only. Unstable cycles are not computed; for these, use a
  continuation package (AUTO, MatCont, BifurcationKit) — a natural extension.
* Hand-written RK4 is tested for fourth-order convergence and agreement with SciPy spike counts.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
./run_all.sh            # tests + all four scripts; figures land in ./figures
```

## Possible extensions

* Compute the first Lyapunov coefficient at the HH Hopf point to classify sub/supercritical
  analytically, and trace the unstable cycle with a continuation tool.
* Add a Class I model (Morris–Lecar near SNIC, or HH with an A-current) to contrast f–I curves.
* Fast–slow analysis of the bursting regime: treat `p` as a parameter and overlay the burst
  trajectory on the `(p, V)` bifurcation diagram of the fast subsystem.
* Noise (Euler–Maruyama): stochastic resonance / coherence resonance near the FHN Hopf point.

## References

* Hodgkin & Huxley (1952), *J. Physiol.* 117:500–544.
* FitzHugh (1961), *Biophys. J.* 1:445–466; Nagumo, Arimoto & Yoshizawa (1962).
* Rinzel (1985), reduction of the HH equations; Rinzel & Ermentrout, *Analysis of neural excitability and oscillations*.
* Izhikevich (2007), *Dynamical Systems in Neuroscience*, MIT Press.
* Ermentrout & Terman (2010), *Mathematical Foundations of Neuroscience*, Springer.
