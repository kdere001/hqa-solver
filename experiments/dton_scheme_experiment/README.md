# Galerkin vs Nachbin: discretising the mapped DtoN operator

**Verdict: adopt Galerkin. The Nachbin chain has no conserved energy — an
unforced, inviscid bath gains 6.7e3 × its energy in 2 s, at exactly the rate
its eigenvalues predict — and it does not conserve volume. Galerkin conserves
both. For one viscous, shaken droplet the choice did not change any statistic
by more than halving the time step does.**

<p align="center">
  <img src="fig_energy.png" width="100%">
</p>

## The question

On the variable bottom the Dirichlet-to-Neumann operator comes from a
conformal map, and there are two ways to discretise it:

```
nachbin    D = A2ᵀ (1/M) S A1ᵀ E          spline out, FFT, divide by metric, spline back
galerkin   D = (Δξ/Δx) Pᵀ S P,  P = A1ᵀE   project the exact Dirichlet energy
```

The first is the published scheme (Nachbin, Milewski & Bush, *Phys. Rev.
Fluids* **2**, 034801, 2017). It uses two independently built interpolants, so
nothing makes it symmetric. The second is symmetric positive semidefinite by
construction. `½φᵀDφ` is the kinetic energy only if `D` is symmetric. If it is
not, the system has no Hamiltonian, and energy can grow with nothing driving
it.

## What the matrices say (E0), and what the runs confirm (E1, E2)

| | galerkin | nachbin |
|---|---|---|
| asymmetry ‖D−Dᵀ‖/‖D‖ | 4.2e-16 | 0.32 |
| negative eigenvalues of ½(D+Dᵀ) | 0 | **18** (min −20.7) |
| volume defect max\|1ᵀD\|/max\|D\| | 2.9e-8 | **0.81** |
| inviscid bath growth rate from eig(DK) | 0 | **5.00 /s** |
| E1: bath, γ = ν = 0, 2 s, max\|ΔE\|/E₀ at dt, dt/2, dt/4 | 2.0e-5, 5.1e-6, 1.3e-6 | 6.7e3 at all three |
| E1: volume drift | 4.3e-8 | 1.7e-2 |
| E2: one droplet, max\|ΔE\|/mgh₀ at dt, dt/2 | 1.6e-4, 1.7e-5 | 2.2e4, 1.9e4 |

Galerkin's energy error falls by exactly 4× per halving of dt, so it is
integrator error. Nachbin's does not move with dt, so it comes from the
operator, and it grows as `e^{2σt}` with a fitted σ = 5.13 /s against the
5.00 /s read off the matrix beforehand. The growing mode sits at 236 Hz,
|k| = 36 /cm. The model's viscosity (ν = 0.2) damps it completely, so viscous
runs do not blow up. The volume defect and the threshold shift remain.

Four more findings came out of the audit:

* **The "unexplained 2.4% offset"** between the two energy forms is the stored
  metric. `M.txt` integrates to **7.800**, not the pool length 8.000. Nachbin
  divides by `M` and Galerkin never uses it. Rescaling `M` (in a local copy)
  takes the offset from +2.53% to −0.04%.
* **The Faraday threshold moves:** γ_F = 6.039 under Galerkin against 5.776
  under Nachbin, which is −4.4%. The recorded 5.768 came from the chain. A
  Galerkin run at "0.80 γ_F = 4.614" is really at 0.764 of its own threshold.
* **The droplet that drifts away from x = 0 is not a bug.** On an inviscid
  bath the symmetric bouncing state is unstable (~11 /s). With the operator
  mirror-symmetrised the droplet stays at x = 0 exactly, and 1e-9 and 1e-6
  seeds grow at the same rate, independently of dt. The seed is the ~1e-6
  mirror asymmetry of the stored text matrices. With ν = 0.2 the state is
  stable.
* **`WaveSimulation.energy()` mis-measures mapped pools.** It drops the
  Nyquist mode from the surface-tension term, which the kick keeps. On a
  mapped pool that leaves a dt-independent 4.4e-4 floor that would fail
  Galerkin at a 1e-4 gate it in fact passes. The fix belongs in `HQA.py`.
  This folder uses `−½σ η·η_xx`.

## And for the physics (E4)

One droplet in the right cavity at 0.80 × each scheme's own γ_F, ν = 0.2,
3 starts × {dt, dt/2} × 2 schemes, 10 s. Every run is chaotic. Across 20
statistics × 3 starts, the gap between the schemes beats the larger of their
own dt → dt/2 spreads in **7 of 60** cases (median ratio 0.39), and no
statistic does so consistently. One tendency is suggestive but not
established: max |η| runs 9–19% higher under Galerkin. It is confounded by
Galerkin being shaken 4.6% harder in absolute γ.

<p align="center">
  <img src="fig_operator.png" width="100%">
</p>

## Reproduce

```bash
python experiments/dton_scheme_experiment/operator_audit.py           # E0, ~1 min
python experiments/dton_scheme_experiment/energy_tests.py --all       # E1, E2, mirror, ~5 min
python experiments/dton_scheme_experiment/threshold.py                # E3, ~5 min
python experiments/dton_scheme_experiment/dynamics.py --T 10          # E4, ~15 min on 7 procs
python experiments/dton_scheme_experiment/plot_dton_schemes.py        # all three figures
```

`dynamics.py` reads each scheme's γ_F from `threshold.npz`, so run
`threshold.py` first. The `.npz` files are gitignored. Every number above is
printed by one of these commands.

## Files

| file | role |
|---|---|
| `common.py` | builder (one spring k for both schemes, from the Galerkin added mass), the integrator step, recorder, the consistent energy functional, dense operators. |
| `operator_audit.py` | E0: the matrices, the stored files, the metric rescaling, flat-skyline accuracy. Writes `operator_audit.npz`. |
| `energy_tests.py` | E1 bath, E2 droplet, and the mirror-anomaly runs. Writes `energy_bath.npz`, `energy_drop.npz`, `mirror.npz`. |
| `threshold.py` | E3: γ_F of the right cavity per scheme, and why `local_faraday_threshold`'s bisection fails here. Writes `threshold.npz`. |
| `dynamics.py` | E4: twelve shaken runs and their windowed statistics. Writes `dynamics.npz`. |
| `plot_dton_schemes.py` | `fig_operator`, `fig_energy`, `fig_dynamics` from the `.npz`, plus the E4 gap/spread census. |
| `RESULTS.md` | the full record, every number with its command. |

Nothing outside this folder is modified. `HQA.py` and the sibling
experiment folders are imported through a path bootstrap. The two local
experiments, the mirror-symmetrised operator and the rescaled `M`, are made
on in-process copies.

## What this does not establish

That Galerkin is *accurate*. It is 11–60× better than Nachbin for k ≤ k_F on
flat skylines, but worse near Nyquist, and the real geometry has no exact
answer to check against. Which of 7.8 and 8.0 is the true pool length. That
the one-droplet dynamics is scheme-independent: E4 can only rule out effects
larger than the chaotic dt spread. Anything about two droplets or walking.
See `RESULTS.md`.
