# Ghost vs real: the verdict

**`real` conserves both energy and momentum; `ghost` conserves neither.
Use `real`.**

Run `python experiments/ghost_method_experiment/conservation.py --all` to reproduce
(~4 min; writes `conservation.npz`), then
`python experiments/ghost_method_experiment/plot_conservation.py` for the figures
`fig_ghost_mechanism.png` and `fig_ghost_measurement.png`.

See `README.md` for the short version. This file is the full record.

## Why conservation laws are the arbiter

We already had a variational argument that `real` is the unique Hamiltonian
choice — one potential `U = k(R[eta]-y_s)^2/2` generating both forces by
differentiation. But that is an argument about the model's own structure. A
conservation law is a constraint the model must obey *however* it is built, so
it can referee between the two without assuming either of them.

All runs: flat pool, **inviscid, unshaken, no air drag** — the regime where both
laws hold exactly, so any drift belongs to the contact model.

## Headline

Worst case over `vx0 ∈ {1, 3, 8}` and the asymmetric-wave case:

| mode | worst \|ΔE\| / KE_impact | worst \|ΔP\| / P₀ |
|---|---|---|
| **`real`** | **4.7e-5** (see note) | **1.7e-14** |
| `ghost` | 23.2 | 0.621 |

`real` sits at machine precision on momentum and at integrator error on energy;
`ghost` is 13–14 orders of magnitude away on momentum.

## Momentum turns out to be the sharper instrument

This was the new diagnostic, and it earns its place — though not in the way I
expected. It is not that momentum sees the bigger violation: `ghost`'s energy
leak is the louder of the two (+23 KE_impact against 62% of P0). It is that the
momentum **null** is far cleaner. The symplectic step conserves momentum
exactly, so `real` lands at 1.7e-14; energy holds only to O(dt²), so `real` has
a floor there set by the integrator rather than by the contact model, and a
small leak would hide under it. That is the difference between a bound and a
measurement.

| mode | `vx0`=1 | 3 | 8 | asym wave, `vx0`=0 |
|---|---|---|---|---|
| `real` ΔE | −0.0000 | −0.0000 | −0.0000 | −0.0000 |
| `ghost` ΔE | +19.6 | +23.2 | +17.5 | **+21.8** |
| `real` ΔP | −8.0e-15 | −1.7e-14 | −1.2e-14 | +9.8e-15 |
| `ghost` ΔP | +0.162 | +0.621 | +0.486 | **−0.0365** |

### The asymmetric-wave case was the point

The momentum test has a trap: with a *symmetric* quiescent start, `R[eta_x] = 0`
by symmetry, nothing is exchanged horizontally and both modes pass trivially —
confirmed, both give raw `ΔP` below 1e-15 there, which is the control that the
harness is sound.

Adding an asymmetric ambient wave at `vx0 = 0` breaks that degeneracy, and
`ghost` fails **both** laws in it (ΔE +21.8, ΔP −0.0365) with the droplet not
moving at all. That is the case I care about most, because it closes the last
escape: the violation is not an artifact of a droplet being dragged sideways,
it is there whenever one surface is read while another is pushed.

## Ghost is the infinitely-heavy-fluid limit of real

`ghost` is not arbitrary: it is exactly what `real` becomes when `m_a/m -> ∞`,
i.e. when the droplet pushes on a fluid too heavy to respond. Widening the
kernel to raise `m_a/m` makes the modes converge:

| `m_a/m` | 0.72 | 2.12 | 6.61 | 27.6 | 126 | 692 |
|---|---|---|---|---|---|---|
| `ghost` ΔE | 13.3 | 13.0 | 5.93 | 1.67 | 0.384 | 0.063 |
| `ghost` ΔP | 0.577 | 0.301 | 0.061 | 0.0043 | 2.6e-4 | 1.2e-5 |

So the useful statement is not "ghost is wrong" but: **ghost is an approximation
valid when the entrained fluid is much heavier than the droplet, and at the
physical `m_a/m = 2.1` that approximation is violated by ~13 impact-energies and
30% of the momentum.**

## Validation

- **The momentum functional is new** (`P_fluid = rho * ∫ eta*phi_x dx`), so it
  was validated before use: correct sign for left- and right-going travelling
  waves, exactly zero for a symmetric standing wave, and conserved to **3.6e-15**
  relative over 8000 steps of free evolution with no secular drift.
- **`dt` refinement.** `real`'s energy drift falls 4.6x when `dt` is halved —
  O(dt²) integrator error, not a leak. Its momentum drift stays at ~1e-14
  *regardless* of `dt`: momentum is conserved **exactly**, energy only to O(dt²).
  That asymmetry is expected — momentum is a quadratic invariant the symplectic
  scheme preserves, while energy carries the usual shadow-Hamiltonian error.
- **Per-bounce cross-check.** `ghost`'s *total* energy injection grows with
  bounce count, so it cannot reproduce a single previously-recorded number. The
  run-independent invariant is the first-bounce leak: measured **+1.36** against
  theory `4m/m_a = 1.89` and a previously recorded +1.77 — same order and sign,
  with the spread reflecting sensitivity to where contact onset is detected.
  `--long` runs the same case out to 19 bounces and shows what "grows" means:
  the first four steps are 1.50, 1.62, 1.75, 1.87 KE, near the single-impact
  estimate, but by bounces 18–19 they are 12.3 and 20.3, reaching +92 KE in
  total. The step size is not an invariant — only the first one is. (That
  first step, 1.50, is the same quantity as the +1.36 above, read from the
  plateau between impacts rather than at onset; the gap is presumably the
  onset sensitivity just mentioned.)

## What this does NOT establish

It shows which mode is **self-consistent**, not which matches a laboratory
walker. Both inherit 2D's overstated wave radiation (no `1/sqrt(r)`
spreading), so `real` winning here says nothing about whether it reproduces
measured walking speeds — which it currently does not (terminal speed ~0.2 cm/s
against an experimental 1–2 cm/s).

The `real` self-drag remains large and is set partly by the calibrated kernel
width `s`. Conservation says you may not simply delete it, since the same
derivative produces the spring force; it does not say its magnitude is right.
