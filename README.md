# HQA Solver

Hydrodynamic quantum analog: 1D water-wave solver for walking-droplet /
pilot-wave dynamics, with conformal-mapped variable-depth pools.

Capstone project (Minerva CP193/CP194, 2026–2027) — Kaan Dere.

## Status
Working 1D solver. Current version: `HQA_v8.py`.

**Important dependency:** the solver currently requires pre-computed matrices
(`A1.txt`, `A2.txt`, `M.txt`, `xi.txt`, `xiN.txt`) to run. These encode the
conformal mapping / pool geometry and are committed to the repo as inputs.

Generating these matrices independently — via our own Schwarz–Christoffel
mapping implementation (`sc_stripmap.py`) — is in progress and not yet
confirmed feasible. Progress notes: `sc_stripmap_progress.md`.

## Files
| File | Purpose |
|------|---------|
| `HQA_v8.py` | Main solver (current version) |
| `HQA_runner_8.py` | Runs the solver |
| `HQA_runner_8_flat.py` | Runner for the flat-pool case (no droplet) |
| `HQA_runner_8_drop.py` | Single droplet on a flat pool |
| `test_droplet.py` | Validation ladder for the droplet contact model |
| `make_droplet_animation.py` | Renders a bouncing-droplet animation to `figures/` |
| `HQA_Sanity_Checks.ipynb` | Validation / sanity checks |
| `sc_stripmap.py` | Schwarz–Christoffel strip-map work (in progress) |
| `SC_Mapping_Validation.ipynb` | Validating the SC mapping |
| `sc_stripmap_progress.md` | Running notes on the SC-mapping effort |
| `ghost_method_experiment/` | **Negative result:** why the ghost surface was abandoned |
| `force_law_experiment/` | **Negative result:** why the capped power law was abandoned |
| `A1, A2, M, xi, xiN (.txt)` | Precomputed input matrices (required to run) |

## Droplet dynamics

One droplet, vertical linear spring + horizontal surface-gradient drive, coupled
back to the fluid as a localized pressure. `python HQA_runner_8_drop.py`.

The geometry is 2D `(x, z)`, so the droplet is an infinite cylinder and mass,
force and spring constant are all **per unit transverse length** (`m` in g/cm,
`F_N` in dyn/cm, `k` in g/(s²·cm)). That is what makes `P = F_N / width` come out
in dyn/cm².

```
delta   = eta_read(x_d) - (y_d - R)          contact iff delta > 0
F_N     = max(k*delta + c*d(delta)/dt, 0)
m*y_dd  = -m*g(t) + F_N
m*x_dd  = -F_N * d(eta_read)/dx
phi_t  += -P/rho,        P(x) = F_N * G(x - x_d)
```

A single Gaussian kernel `G` (width `s`, normalized so `sum(G)*dx == 1`) both
reads the surface under the droplet and spreads the reaction back onto it, which
makes read and spread exact discrete adjoints.

**`s` is physical, not a smoothing knob.** It sets the fluid the droplet
entrains: `m_a = rho / (dx * G·DtoN(G))`, which tends to `2*pi*rho*s^2` in deep
water. The contact oscillator therefore runs on the *reduced* mass
`mu = m*m_a/(m+m_a)`, so `t_c = pi*sqrt(mu/k)` — not `pi*sqrt(m/k)`. On the
default flat pool `m_a = 2.1 m`, so deriving `k` from the bare mass makes the
spring 1.5x too stiff. Default `s = max(R, 1.5*dx)`; hold it fixed under grid
refinement.

That model is accurate while the contact is shorter than the time waves need to
leave the footprint, `s/c_min ≈ 1.75 ms`: measured contact times match to 1–3%
at `t_c ≤ 1 ms` and drift to ~7% by 3 ms, where radiation takes over.

### Animation

```
# the three reference cases, all released 1 mm up so only shaking and vx differ
python make_droplet_animation.py --shake 0    --vx0 0 --h0 0.10 --T 0.30 --out figures/1_still.mp4
python make_droplet_animation.py --shake 0.80 --vx0 0 --h0 0.10 --T 1.00 --out figures/2_shaken.mp4
python make_droplet_animation.py --shake 0.80 --vx0 3 --h0 0.10 --T 1.00 --out figures/3_shaken_walking.mp4
```

Writes to `figures/`, which `.gitignore` keeps out of the repo. Four panels:

1. **near field, true aspect ratio** — the bounce and the contact dimple. The
   camera follows the droplet, and the surface is tiled periodically so the
   window can straddle the box edge.
2. **full domain, vertical scale exaggerated** — the wave train. The droplet is
   drawn to the *same vertical scale as the waves* here (2R = 800 µm tall), so
   its size and height are directly comparable to the wave amplitude; it leaves
   the top of the frame on the higher bounces. The shaded band marks what panel
   1 is showing.
3. south-pole height and normal force, with a moving cursor.
4. `x(t)` and `vx(t)` — `vx` changes only during contact, so it moves in steps.

### Why a droplet on a still bath damps out

It hands about **87%** of its kinetic energy to the wave field on every impact
(restitution `e = 0.34`), which is the added-mass recoil: the fraction lost is
`4*m*m_a/(m+m_a)^2`, and with `m_a = 2.1 m` that is most of it. Real droplets
lose a comparable fraction — measured restitutions on a bath are ~0.1–0.4.

**The spring constant cannot fix this.** Measured across a 1600x range of `k`,
restitution only moves between 0.35 and 0.65, and a *stiffer* spring makes it
slightly worse, converging on the two-body floor `sqrt(1 - 4*m*m_a/(m+m_a)^2)`
= 0.358. The loss floor is set by `m_a/m`, not by `k`:

| `t_c` target | 0.3 ms | 1 ms | 3 ms | 6 ms | 12 ms |
|---|---|---|---|---|---|
| `e` | 0.346 | 0.338 | 0.424 | 0.561 | 0.655 |

The kernel width *is* a knob (it sets `m_a/m`), and the measured restitution
tracks the two-body prediction closely — but pushing `e` toward 1 that way means
a footprint many times the droplet radius, which is no longer a droplet.

| `s/dx` | 1.0 | 1.71 | 3.0 | 6.0 | 12.0 |
|---|---|---|---|---|---|
| `m_a/m` | 0.72 | 2.12 | 6.61 | 27.6 | 126 |
| `e` measured | 0.088 | 0.340 | 0.720 | 0.926 | 0.984 |
| `e` two-body | 0.160 | 0.360 | 0.737 | 0.930 | 0.984 |

**What actually keeps a droplet bouncing is the vibrating bath**, which
resupplies that energy every cycle. That is the whole mechanism of the
bouncing-droplet system.

### The walker regime: subcritical shaking

`faraday_threshold(pool, physical, N, dt)` bisects for the smallest `gamma` at
which the bare bath is linearly unstable, measured on the discrete system
actually being integrated. On the flat pool (L=6, H=0.5, N=256, 80 Hz drive):

| `nu` | 0.02 | 0.05 | 0.10 | 0.20 |
|---|---|---|---|---|
| `gamma_F` | 1.04 | 1.40 | 2.23 | **4.15** |

The threshold also depends on the **box**, not only the fluid: it is lowest when
an integer box mode lands on the Faraday wavenumber. At `nu = 0.02`, `L = 6` and
`L = 12` both give 1.07 (same 2.65% mode mismatch) while `L = 24` gives 0.38
(0.20% mismatch). **Re-measure whenever `L` or `N` changes.**

Real walker experiments run at `Gamma` ~ 3–4.5 g, which `nu = 0.2` reproduces.
Use it; `nu = 0.02` makes the bath about 10x too fragile to shake realistically.

Set `SHAKE_RATIO = gamma/gamma_F` just below 1. There the bath's own free waves
decay, so nothing patterns spontaneously, but the standing wave the droplet
builds with its own impacts survives — and the closer to 1, the longer it
survives. That persistence is the *memory* of the pilot-wave system.

At `nu = 0.02`, released 200 µm up with no horizontal velocity:

| `gamma/gamma_F` | 0.50 | 0.65 | 0.80 | 0.90 | 0.95 |
|---|---|---|---|---|---|
| bounces in 0.8 s | 63 | 63 | 56 | 52 | 47 |
| apex, first → last-5 [µm] | 119→69 | 183→69 | 253→103 | 303→451 | 328→294 |

At 0.80 the surface spectrum peaks at box mode **n = 9**, which is the Faraday
mode (`k_F = 9.18` → `n = 8.77`) — so the persistent wave is the droplet's own,
at the right wavelength.

> **WARNING — the shaking results below were run supercritically.**
> They used `gamma = 0.80 x 1.582 = 1.266`, where 1.582 came from an earlier,
> buggy `faraday_threshold`. The corrected `L=6` threshold is **1.067**, so that
> `gamma` was **1.19x the true threshold**, growing the Faraday mode at +3.3/s.
> The 1 s runs look plausible because the instability needs ~2 s to dominate; the
> 2 s runs are garbage. The three reference animations are affected, and the
> "pilot wave at the Faraday wavelength" was partly spontaneous bath patterning.
> **Everything in this section and the next needs redoing at `nu = 0.2`.**

**Stay at or below `gamma/gamma_F = 0.80`.** That is the converged regime:

| | t=0.2 | t=0.4 | t=0.6 | t=0.8 | t=1.0 |
|---|---|---|---|---|---|
| `N=256, dt_fac=1e-3` | 2.66 | 1.25 | 2.01 | 2.03 | 1.45 |
| `N=256, dt_fac=5e-4` | 2.66 | 1.25 | 2.02 | 2.02 | 1.46 |
| `N=512, dt_fac=1e-3` | 2.66 | 1.25 | 2.02 | 2.02 | 1.46 |

(`vx` in cm/s at `gamma = 1.266`, released 1 mm up with `vx0 = 3` cm/s.) Halving
`dt` and doubling `N` both reproduce the trajectory to three digits over a full
second.

At `gamma/gamma_F = 0.90` it is **not** converged: halving `dt` changes `vx` at
t=0.8 from 0.34 to 5.12 cm/s. The two runs agree to t=0.6 and then separate,
which is chaos rather than blow-up — but either way individual trajectories
there are not reproducible, so do not quote them.

Note the bouncing is multi-periodic rather than cleanly period-doubled; picking
out the clean bouncing modes needs a parameter sweep, which has not been done.
Also, with shaking on the energy budget is not expected to close — the drive
does work on the system. Set `SHAKE_RATIO = 0` to check conservation.

### Horizontal motion: the wave brakes the droplet

Give the droplet an initial `vx` and it does not coast. Released 1 mm up into a
bath at `0.80 gamma_F`, over 0.8 s:

| `vx0` [cm/s] | 0 | 1 | 3 | 6 | 12 |
|---|---|---|---|---|---|
| `vx` final | 0.00 | −1.13 | 0.34 | −1.07 | 9.96 |
| net drift [cm] | 0.000 | 1.163 | 1.616 | 3.804 | 8.291 |

At `vx0 = 1` and `6` it ends up moving *backwards*: the droplet lands on the
wave it made a moment ago and gets pushed around by it. That coupling is the
whole point of the pilot-wave system, and it is what `m*x_dd = -F_N * d(eta)/dx`
buys you.

Release height is not delicate — from 200 µm to 2 mm the peak normal force stays
in the 10–18 `mg` range and penetration under 1 grid cell.

### Contact modes: which surface the droplet measures itself against

`ContactModel.mode` picks the reference surface for the penetration `delta` and
for the slope that drives the horizontal force. The three choices are genuinely
different physics, not numerical variants.

**This section is superseded by `ghost_method_experiment/`**, which settles it
with conservation laws rather than argument: `real` holds energy to 4.7e-5 (an
O(dt^2) integrator floor, not a leak) and momentum to 1.7e-14, while `ghost`
leaks 23.2 and 0.621 on the same two. Every current experiment passes
`mode="real"` explicitly, although the `ContactModel` dataclass default is
still `"hybrid"`.

| mode | depth from | slope from | energy | self-drag |
|---|---|---|---|---|
| `"real"` | actual surface | actual surface | closes | **present, and it dominates** |
| `"ghost"` | droplet-free fork | droplet-free fork | **injects ~4m/m_a per impact** | absent |
| **`"hybrid"`** (default) | actual surface | droplet-free fork | closes | absent |

**`"real"` uses no ghost at all.** `manage_ghost` returns immediately, so the
droplet reads `delta` and the slope off the surface it is currently denting — it
sits in its own crater. Vertically that is the mechanically consistent choice:
droplet, spring and entrained fluid form a two-mass oscillator, which is what
gives the verified `t_c = pi*sqrt(mu/k)`, and read and spread stay adjoint so
energy closes.

Horizontally it is not. The crater lags behind a moving droplet, so the droplet
is permanently climbing backwards out of its own hole. Measured on the walking
case (1 mm release, `vx0 = 3`, 1 s):

| | |
|---|---|
| crater depth under the droplet | up to 96 µm |
| self-dimple share of *instantaneous* slope | 10% |
| self-dimple share of **net horizontal impulse** | **89%** |

The ambient wave's slope is larger but oscillates in sign and cancels; the
self-dimple's is small but systematic, so it is what survives the integral.

**`"ghost"`** removes that, but reading `delta` off a surface the droplet is not
pushing on breaks read/spread adjointness: the droplet rebounds as if off a
rigid wall while the fluid separately absorbs the impulse, injecting about
`4m/m_a` = 1.9 times the impact kinetic energy per bounce, without bound.

**`"hybrid"`** takes depth from the real surface and slope from the ghost. The
depth half of that is **derived**: for the spring to be a spring there must be a
potential `U = k*delta^2/2` whose gradient gives the force on both ends, which
requires `delta` to be the gap between the two things the spring connects — and
the fluid's position, as the force sees it, is the kernel average of the REAL
field, because that is the field `P` acts on. Measured: `real` conserves to
-0.000 at `vx0` = 0, 3 and 8.

The slope half is **a judgment call, and the evidence does not settle it.** See
the open question below. Measured, still bath, `nu = 0.02`:

| mode | `dE`/KE_impact | `vx`: 3.0 → 0.25 s → 0.5 s → 1.0 s | net drift |
|---|---|---|---|
| `real` | −0.994 | 1.91 → 1.89 → 1.43 | +1.96 cm |
| `hybrid` | −0.994 | 3.31 → 4.50 → 6.14 | +4.53 cm |
| `ghost` | **+3.788** | 1.44 → −11.0 → −13.0 | −1.60 cm |

(−0.994 is viscous dissipation at `nu = 0.02`, not a leak.)

**Correction: hybrid DOES leak, and the table above could not see it.** That run
had `vx0 = 0`, where the leak term `F_N*vx*(s_r - s_g)` is identically zero by
construction. Inviscid and unshaken, where the budget must close exactly:

| mode | `vx0=0` | `vx0=3` | `vx0=8` |
|---|---|---|---|
| `real` | −0.000 | −0.000 | +0.000 |
| `hybrid` | −0.000 | **+0.034** | **+0.243** |
| `ghost` | +29.9 | +27.8 | +28.9 |

The leak is exactly the self-drag power: hybrid removes the drag force from the
droplet, but the fluid still receives the pressure, so that work goes
unaccounted. Hybrid is ~1000x better than ghost, but it is not conservative.

With the self-drag gone the droplet **accelerates** — the pilot wave propels it,
which is the walker mechanism. Converged: at `gamma/gamma_F` = 0.70 and 0.80,
`N = 512` and halved `dt` reproduce `vx(1 s)` to 6.13 / 6.15 / 6.15 and 84
bounces in every case.

### Terminal speed with physical parameters

`stokes_drag_per_length(R)` gives the flight-phase air drag, `3*pi*mu_air`
= 1.71e-3 g/(s cm), independent of `R` once the sphere's `6*pi*mu*R*v` is spread
over its own diameter. `ContactModel.air_drag` applies it to both components at
all times. The walker literature also carries a contact term proportional to
`F_N`; in `"real"` mode this model already generates a contact-proportional
horizontal force of its own (the self-drag), so the two would likely
double-count.

Run at `nu = 0.2`, `L = 24`, `gamma_F = 3.784 g`, released 500 µm up (whose free
bounce period is 1.86x the drive, nearest the period-2 resonance), `real` mode
plus Stokes drag only:

| `gamma/gamma_F` | `vx0` | 0–0.5 s | 0.5–1 | 1–1.5 | 1.5–2 |
|---|---|---|---|---|---|
| 0.90 | 0.5 | 0.34 | 0.25 | 0.21 | 0.20 |
| | 1.5 | 0.91 | 0.64 | 0.39 | 0.21 |
| | 4.0 | 3.28 | 1.75 | 0.90 | 0.33 |
| 0.97 | 0.5 | 0.27 | −0.02 | 0.03 | 0.07 |

The bouncing now phase-locks — measured periods 24.7–29.7 ms against the
period-2 target of 25.00 ms — which is the prerequisite for walking and was
absent at `nu = 0.02`. The three initial conditions converge to within 0.127
cm/s, and the `vx0 = 0.5` row flattens rather than continuing its Stokes decay,
so there is a hint of a terminal speed near **0.2 cm/s**. Experimental walkers
run at 1–2 cm/s, so that is 5–10x too slow, and at `0.97 gamma_F` it goes
erratic.

**Probable cause: the geometry, not the contact mode.** In 2D radiated waves do
not spread (no `1/sqrt(r)` decay), so wave radiation drag is systematically far
stronger than in 3D. In `real` mode that self-drag is variationally mandated and
plausibly swamps the propulsion; `hybrid`, which deletes it, overshoots into
unbounded acceleration. The physical answer is likely between the two and may not
be reachable in 2D at all.

### Open question: which slope is right

Measured during the walking run:

```
horizontal impulse from the ambient wave   +0.01500
self-drag impulse (removed in hybrid)      -0.01504
```

Equal and opposite to 0.3%. That is probably not coincidence — the "ambient"
field at the droplet IS its own earlier impacts, and the self-dimple is its
current one, so a near-cancellation says the droplet sits in a balance between
the wave it is making and the wave it made. **If that balance is physical, then
`real` is right and the hybrid acceleration is an artifact of deleting one half
of it.** In the walking run `|leak| / |dKE_x| = 0.68`, so the energy books are
not clean enough to trust the acceleration's magnitude either.

**The variational structure favours `real`.** One potential
`U = k(R[eta] - y_s)^2/2`, with `R[eta] = integral G*eta`, generates BOTH forces
by differentiation: `-dU/dy` is the spring force, and `delta U / delta eta = F_N*G`
IS the pressure — the spreading kernel is not a free choice, it is what you get
by differentiating the read. That is the Zakharov Hamiltonian structure of water
waves, with `eta` and `rho*phi` canonically conjugate.

Differentiating horizontally, `d(R[eta])/dx_d = R[eta_x]` (by parts), so the
variationally correct horizontal force uses the **real** slope. Ghost mode is
worse still: its `U` does not depend on the real field at all, so the correct
pressure would be zero while we apply `F_N*G` anyway.

So `real` is the unique choice that keeps the system Hamiltonian, and the
self-drag is mandated by the same derivative that produces the spring force —
you cannot keep one and drop the other. `hybrid` is a deliberate step outside
that framework, and its leak is the measurable price.

**What would settle it:** add explicit air drag `-C_drag*vx`, the term walker
theory uses, and check which mode gives a sensible terminal walking speed.
`real` mode with drag is both exactly conservative and closest to standard
walker models; if it reproduces physical speeds, `hybrid` is an unnecessary
hack. That experiment has not been run.

## Running