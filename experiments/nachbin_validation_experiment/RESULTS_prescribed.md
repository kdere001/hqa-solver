# Prescribed-bounce droplets on the Galerkin pool: results

Script: `prescribed_bounce.py`. Data: `prescribed_<case>.npz`, `prescribed_landscape_*.npy`.
Figure: `prescribed_trajectories.png`.

## Setup

The droplet model is Nachbin, Milewski & Bush (PRF 2, 034801, 2017), eqs. (1)–(3). I checked the
model against the paper's text (thales.mit.edu copy): g(t) = g[1 + Γ sin(ω0 t)], and
F(t) = (2π²mg/(ω0 Tc)) sin(πτ/Tc) with τ = t mod T_F and Tc = T_F/4.

- Horizontal motion only: m X'' + c F X' = −F η_x(X). m = (4/3)πR³ρ = 1.704e-4 g, c = 0.01 s/cm.
- Wave forcing: −P_d/ρ in the φ_t (kick) equation, with P_d = F/(πR²) on |x − X| < R.
- Constants: R = 0.035, ρ = 0.949, σ = 20.6, ν = 0.16, g = 981, 80 Hz.
- Pool and solver: `geometry.build_pool()` (Galerkin mapped DtoN) and HQA's `WaveSimulation`
  kick/drift. N = 256, dt = 3.125e-5, so there are exactly 800 steps per T_F and 200 per contact.
- Γ_F = 5.4199 (`silicone_thresholds.json`).
- Start: flat bath, droplets at rest at x = −1.4375 and +1.4575 (the right one offset by +0.02).
  Each run lasts 10 s (400 T_F). The state is sampled every 20 steps (40 samples per T_F).

Checks (`--checks`):
- Impulse per contact: Σ F dt = 4.17983e-3 against m g T_F = 4.17992e-3 (relative error −2e-5).
- Convention: HQA's `g_of_t` = g0(1 + γ sin Ωt) with Ω = ω0 matches the paper exactly. Contact
  starts at t = n T_F, i.e. ω0 t ∈ [0, π] mod 4π.
- Faraday wave: k_F = 13.2 /cm, λ_F = 0.475 cm (Nachbin: 0.47).
- Bare bath at 0.92 Γ_F (4.986), seeded with noise of size 1e-5: η_max goes from 3e-5 to 4.4e-7
  over 4 s, so the bath stays bounded. There is a very slow late regrowth (2.5e-7 at 2 s, 4.4e-7
  at 4 s), which is irrelevant at the droplet amplitudes (~1e-2).

## Deviations and discretisation choices

1. **Top-hat on a coarse grid.** dx = 0.03125 and 2R = 0.07, so I integrated the top-hat exactly
   onto grid cells: cell i gets P0·|cell ∩ [X−R, X+R]|/dx. This touches 3–4 cells, keeps
   dx·ΣP = P0·2R exactly, and moves continuously with X.
2. **Slope read.** The baseline averages the spectral η_x over the same cell weights. This is
   the discrete adjoint of the spread, equal to (η(X+R) − η(X−R))/2R in the continuum, with
   sinc(k_F R) = 0.965. Case `two44pt` instead uses Nachbin's pointwise read: the exact Fourier
   interpolation of η_x at X.
3. **Domain mean of P removed.** A uniform pressure is a pure gauge, but the Galerkin DtoN
   annihilates constants only to ~2e-6, so the growing mean of φ would leak into η.
4. **Drag in the time step.** The drag c F X' is explicit in the opening half-kick and implicit in
   the closing one.
5. **Diagnostics that are not Nachbin's model.** These are labelled as such in the table:
   - `_a2`: a resolved footprint of half-width 2dx, with the same total load.
   - `_p025`, `_p010`: the wave-making pressure scaled by 0.25 and 0.10.
   - `flat0xx`: a flat pool with H = 0.42 (Γ_F,flat = 4.540), with a 0.2 cm/s seed velocity.

## Census

"Outside" is the fraction of time a droplet is outside its OWN drawn side cavity (0.9 < |x| < 2.1
on its own side). "osc" is ptp(x) over the second half. "2h" means second half. Nothing blew up.

| case | Γ | Γ/Γ_F | drop | outside | x range | osc | rms vx (all / 2h) | mean x (all / 2h) | exit time, peak vx |
|---|---|---|---|---|---|---|---|---|---|
| single44 | 4.400 | 0.81 | R | 96.6% | +1.46..+2.32 | 0.005 | 0.43 / 0.005 | +2.27 / +2.29 | 0.34 s, 3.8 cm/s |
| single47 | 4.700 | 0.87 | R | 96.8% | +1.46..+2.46 | 0.012 | 0.45 / 0.005 | +2.40 / +2.46 | |
| single52 | 5.200 | 0.96 | R | 97.1% | +1.46..+2.48 | 0.023 | 0.49 / 0.010 | +2.40 / +2.44 | |
| **two44** | 4.400 | 0.81 | L | 97.3% | −1.44..+2.34 | 0.007 | 1.01 / 0.008 | +1.96 / +2.29 | 0.27 s, 4.1 |
| | | | R | 96.6% | +1.46..+2.30 | 0.007 | 0.49 / 0.008 | +2.26 / +2.29 | 0.34 s, 3.8 |
| **two080** | 4.336 | 0.80 | L | 97.2% | −1.44..+2.31 | 0.007 | 1.00 / 0.008 | +1.96 / +2.29 | 0.28 s, 4.1 |
| | | | R | 96.6% | +1.46..+2.31 | 0.007 | 0.47 / 0.008 | +2.27 / +2.29 | 0.34 s, 3.7 |
| **two086** | 4.661 | 0.86 | L | 97.4% | −1.44..+2.36 | 0.009 | 1.05 / 0.010 | +1.98 / +2.28 | 0.26 s, 4.5 |
| | | | R | 96.9% | +1.46..+2.32 | 0.009 | 0.51 / 0.010 | +2.26 / +2.28 | 0.31 s, 4.2 |
| **two092** | 4.986 | 0.92 | L | 93.0% | −2.45..−0.57 | 0.006 | 0.86 / 0.007 | −2.29 / −2.45 | 0.26 s, 5.7 |
| | | | R | 97.0% | +1.46..+2.46 | 0.007 | 0.47 / 0.008 | +2.41 / +2.45 | 0.30 s, 4.9 |
| two44pt (point slope) | 4.400 | 0.81 | L | 97.8% | −1.44..+2.36 | 0.001 | 0.97 / 0.04 | +2.02 / +2.36 | 0.22 s, 4.0 |
| | | | R | 96.9% | +1.46..+2.27 | 0.001 | 0.43 / 0.04 | +2.17 / +2.18 | 0.31 s, 3.6 |
| single44_a2 | 4.400 | 0.81 | R | 96.6% | −2.45..+1.46 | 0.102 | 1.00 / 0.02 | −2.02 / −2.41 | |
| two44_a2 | 4.400 | 0.81 | L / R | 96.5 / 96.6% | mirror pair, end at ±2.31 | 0.03 | 0.99 / 0.01 | | 0.35 s, 4.1 |
| two080_a2 | 4.336 | 0.80 | L / R | 96.4 / 96.6% | mirror pair, end at ±2.29 | 0.01 | 0.97 / 0.01 | | |
| two086_a2 | 4.661 | 0.86 | L / R | 96.8 / 96.9% | mirror pair, end at ±2.46 | 0.02 | 1.02 / 0.00 | | |
| two092_a2 | 4.986 | 0.92 | L / R | 92.9 / 92.9% | each to its outer shelf ±2.45 | 0.01 | 0.87 / 0.01 | | |
| two44_p025 (P×0.25) | 4.400 | 0.81 | L | 93.0% | −1.44..−0.54 | 0.332 | 0.42 / 0.34 | −0.74 / −0.69 | 0.70 s, 1.4 |
| | | | R | 88.7% | +1.46..+2.14 | 0.026 | 0.22 / 0.02 | +2.08 / +2.11 | 1.03 s, 1.2 |
| two44_p010 (P×0.10) | 4.400 | 0.81 | L | **0.0%** | −1.44..−1.36 | 0.000 | 0.04 / 0.002 | −1.38 / −1.38 | never, 0.19 |
| | | | R | **0.0%** | +1.46..+1.82 | 0.002 | 0.09 / 0.005 | +1.77 / +1.80 | never, 0.29 |
| flat080 (flat pool) | 3.632 | 0.80 Γ_F,flat | – | – | walks steadily | – | 2.84 | – | – |
| flat090 (flat pool) | 4.086 | 0.90 Γ_F,flat | – | – | erratic walking | – | 2.66 | – | – |

η_max over each run is 0.020–0.030 cm (the transient peak), and ~0.005–0.011 cm late. Most of the
late value is the static dimple under each parked droplet.

**What happens.** In every model-faithful run, both droplets start walking from the cavity floor
within ~5 bounces. Within 0.2 s they reach 3.6–5.7 cm/s, and they leave their cavity at t = 0.22–0.35 s.

- **Where they go.** They cross the drawn wall at 2.1, or cross the sills and the middle cavity,
  and coast onto the 0.02 cm shelf. There the waves die and the drag stops them. They park at
  |x| = 2.29–2.46 for the rest of the run.
- **Merging.** In two44, two080, two086 and two44pt, the left droplet crosses the middle cavity and
  the right cavity and parks next to the right droplet. They are on top of each other in
  two44/080/086 (x = 2.287), because the model has no droplet–droplet repulsion.

**Diagnostics.**

- **Free walking.** On a flat deep pool, the same model walks freely at 2.8 cm/s already at
  0.80 Γ_F,flat. Γ = 4.4 is 0.97 of the flat-pool threshold. Our walker is fast and strongly
  propelled, and the sills and shelf do not reflect it.
- **Footprint.** The 2-cell top-hat matters locally. With the droplet held fixed at x = 1.45, the
  contact-averaged slope corresponds to a drift of +1.55 cm/s with a = R, but −0.02 cm/s with
  a = 2dx (`prescribed_landscape_*.npy`). With a = R, the Galerkin operator's grid-scale lopsided
  stencil therefore contributes a spurious self-force at the floor. It is not the cause of the
  escape, though: the resolved `_a2` runs escape just as fast. In `_a2` the motion is an exact
  mirror pair and the droplets swap cavities.
- **Pressure scale.** Trapping appears only when the wave-making pressure is cut by 10×
  (`two44_p010`). Even then both droplets settle into near-static bouncing (osc ≤ 0.002 cm), not
  Nachbin's 0.02–0.3 cm oscillations. At 0.25× the left droplet oscillates regularly
  (ptp 0.33 cm) — but over the sill (−0.54 to −0.85), outside its drawn cavity.

## Verdict

**No.** As specified, the prescribed-bounce model does not trap the droplets on our Galerkin pool,
at Γ = 4.4 or at 0.80/0.86/0.92 Γ_F. Both droplets escape within 0.35 s and spend 93–98% of the
run outside their own cavity. This is the opposite of Nachbin's result (trapped, oscillation
ranges 0.02–0.3 cm). It is worse than our free-bouncing model, which left 35–93% of the time.

The cause is a too-strong pilot wave, not the vertical dynamics:

- The 1D reduction with a 3D force spread over a strip of width 2R gives a line load of
  2F/(πR) ≈ 3 dyn/cm.
- That produces waves of 50–300 µm, slopes of ~0.05, and walking speeds of ~3–5 cm/s (v ~ slope/c).
- Real walkers at these parameters move at ~1 cm/s.

With a 10× weaker forcing the droplets stay put.

**Open questions.** How Nachbin normalises P_d in the 1D code is the main thing to check (the
paper says only F = ∫P_d dA). Others are whether their grid resolves R (ours does not), and their
initial transient.
