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
| `gamma_F` | 1.58 | 2.10 | 3.03 | 4.97 |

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

### Ghost vs real contact — a warning

`ContactModel.mode` chooses the surface the droplet measures itself against:

- `"real"` — the actual surface. Read and spread are adjoint, and the energy
  budget closes: measured drift is `1e-4` of the impact kinetic energy over 32
  bounces.
- `"ghost"` — a droplet-free fork made at each impact, so the droplet does not
  chase its own dimple. Physically motivated, but the surface it *reads* is no
  longer the surface it *pushes*, and each impact **injects** about `4m/m_a`
  times the impact kinetic energy. Measured: `+1.77` per bounce against a
  predicted `1.89`, growing without bound (`+39x` over 0.25 s). The droplet
  bounces higher every time.

Ghost mode is kept because it is the physically motivated reading and is worth
studying, but it is **not** energy-neutral; use `"real"` for anything
quantitative until the leak is addressed.

## Running