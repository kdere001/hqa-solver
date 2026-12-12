# Ghost surface method — a negative result

**Verdict: the ghost surface injects energy without bound, and the reason is
structural. Use `mode="real"`, where the droplet reads the surface through the
same kernel it pushes on.**

<p align="center">
  <img src="fig_ghost_mechanism.png" width="100%">
</p>

## The question

When a droplet contacts the bath, what surface should it measure its
penetration depth against?

The **ghost surface method** says: fork a second, droplet-free copy of the
surface at the moment of impact, and read the depth and the slope from that.
The appeal is that a droplet sitting in its own crater seems to be measuring
itself against a dent it made, which looks like double counting.

The alternative — call it **adjoint kernel coupling** — says: keep one surface,
spread the contact force onto it with a Gaussian kernel `G`, and read the
surface back through that *same* kernel. Nothing is forked.

## Why the ghost method was abandoned

Two reasons, and the second is the real one.

**1. It does not scale.** The fork is per-droplet. Two droplets in contact need
three surfaces (the real one, and one ghost per droplet with the *other*
droplet still present); `N` droplets need `N+1`, each stepped and stored
separately. Panel (a) of the figure above. This was a cost I was willing to pay.

**2. It is not conservative.** This is not. On a flat periodic pool, inviscid
and unshaken, both energy and momentum are conserved *exactly*, so any drift
belongs to the contact model:

| mode | worst \|ΔE\|/KE_impact | worst \|ΔP\|/P₀ |
|---|---|---|
| **`real`** | **4.7e-5** | **1.7e-14** |
| `ghost` | 23.2 | 0.621 |

Panel (b) shows the shape of it: the ghost mode does not *drift*, it climbs one
step per impact. The first few steps are 1.5–1.9 impact energies each, which
brackets the single-impact estimate `4m/m_a ≈ 1.9` — but the steps grow as the
wave field the droplet is bouncing on builds up. Running the same case out
past 16 bounces (`--long`) gives **+54 × KE_impact after 16 bounces and +92
after 19**, with no sign of levelling off.

The mechanism: the droplet rebounds as though off a rigid wall, while the fluid
separately absorbs the impulse. Nothing makes the two agree, because the
surface being read is not the surface being pushed.

## The useful reading: ghost is a limit, not a blunder

`ghost` is *exactly* what `real` becomes as `m_a/m → ∞` — a droplet pushing on
fluid too heavy to respond. If the entrained fluid cannot move, the surface you
push on and the surface you would have found are the same surface.

That is testable by widening the kernel, and the two modes do converge:

| `m_a/m` | 0.72 | 2.12 | 6.61 | 27.6 | 126 | 692 |
|---|---|---|---|---|---|---|
| `ghost` ΔE | 13.3 | 13.0 | 5.93 | 1.67 | 0.384 | 0.063 |
| `ghost` ΔP | 0.577 | 0.301 | 0.061 | 0.0043 | 2.6e-4 | 1.2e-5 |

So the honest statement is not "ghost is wrong" but: **ghost is an
approximation valid when the entrained fluid is much heavier than the droplet,
and at the physical `m_a/m = 2.1` it is violated by ~13 impact energies and 30%
of the momentum.** We cannot get to that limit — `m_a/m` is set by the physics.

<p align="center">
  <img src="fig_ghost_measurement.png" width="100%">
</p>

## Why the replacement is forced, not chosen

Spreading the force with a kernel and reading back through the same kernel is
not a trick that happens to conserve. It is what the Hamiltonian structure
gives. Adding **one** potential `U(δ) = ∫F dδ` to the Zakharov Hamiltonian,
with `δ` the kernel-averaged depth, produces all three couplings by
differentiation:

```
vertical    m ÿ   = -m g(t) + F_N
horizontal  m ẍ_d = -F_N ∫G(x-x_d) η_x dx
on fluid    P(x)  = δU/δη = F_N G(x-x_d)
```

The read and the spread come from the same `U`, so they are adjoints, and the
work the droplet does equals the work the fluid receives — exactly. Reading
from one surface while pushing on another breaks that, which is the ghost
method's failure in one line.

It also fixes the kernel width `s`, which is otherwise a free knob: `s` sets the
entrained mass, `m_a = ρ/⟨G, D[G]⟩ → 2πρs²`, so it is physical and must be held
fixed under grid refinement.

## Momentum turned out to be the sharper instrument

Added as a second diagnostic and it earned its place, though not in the way I
expected. `ghost`'s energy leak is the louder of the two, so momentum is not
seeing the bigger violation — it is giving the cleaner **null**. The symplectic
step conserves momentum exactly, so `real` lands at 1.7e-14; energy holds only
to O(dt²), so `real` has a floor there set by the integrator rather than by the
contact model, and a small leak could hide under it. That is the difference
between a bound and a measurement.

It does need one piece of care. With a symmetric quiescent start `R[η_x] = 0`
by symmetry, no horizontal momentum is exchanged and both modes pass trivially.
The asymmetric-wave case at `vx0 = 0` breaks that degeneracy, and `ghost` fails
both laws in it with the droplet not moving at all.

## Reproduce

```bash
python experiments/ghost_method_experiment/conservation.py --t0    # validate the diagnostic only
python experiments/ghost_method_experiment/conservation.py --all   # ~4 min, writes conservation.npz
python experiments/ghost_method_experiment/conservation.py --long  # ghost energy growth, 19 bounces
python experiments/ghost_method_experiment/plot_conservation.py    # both figures
```

`--t0` runs first either way and **hard-stops the run if it fails**: the
momentum functional `P_fluid = ρ∫η φ_x dx` is validated (correct sign on
left- and right-going waves, exactly zero on a symmetric standing wave,
conserved to 3.6e-15 over 8000 free steps) before any number derived from it is
used.

## Files

| file | role |
|---|---|
| `conservation.py` | the measurement. Diagnostics, T0 gate, both sweeps, and `--long`. Writes `conservation.npz`, plots nothing. |
| `plot_conservation.py` | both figures, from the `.npz`. Re-plotting needs no re-run. |
| `RESULTS.md` | the full record, including validation and what it does not establish. |

`fluid_momentum` is imported from here by the force-law and DtoN experiments.

## What this does not establish

It shows which mode is **self-consistent**, not which matches a laboratory
walker. Both inherit 2D's overstated wave radiation (no `1/√r` spreading),
so `real` winning here says nothing about whether it reproduces measured
walking speeds — which it currently does not. Conservation says the self-drag
may not simply be deleted, since the same derivative produces the spring force;
it does not say its magnitude is right.
