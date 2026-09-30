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
python make_droplet_animation.py --mode real     # physical bounce
python make_droplet_animation.py --mode ghost    # the runaway, for contrast
```

Writes to `figures/`, which `.gitignore` keeps out of the repo. Three panels:
the near field at true aspect ratio (the bounce and the contact dimple), the
full domain with the vertical scale exaggerated (the radiated wave train), and
time traces of south-pole height and normal force. The droplet radius is ~5x the
wave amplitude, which is why the two spatial views use different scalings.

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