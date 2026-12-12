# SC strip-map — progress notes

Goal: generate the conformal-mapping arrays (`xi, A1, A2, M, xiN`) for the HQA solver
ourselves, for arbitrary rectilinear pool geometries, instead of relying on the one
externally supplied matrix set.

## Status: working, but does not reach the target geometry

`sc_stripmap.py` + `SC_Mapping_Validation.ipynb` are complete and validated.
The blocker is prevertex crowding at the specific aspect ratio of the supplied case.

## Why we wrote it

No usable package exists:
- MATLAB **SC-Toolbox** (Driscoll) has the strip map — but no MATLAB/Octave.
- **Julia** `SchwarzChristoffel.jl` maps disk ↔ polygon *exterior*. Wrong domain.
- **Python** `pydscpack` does doubly-connected (annular) regions. Wrong problem.

## Formulation

Canonical strip `w = xi + i·s`, `0 ≤ s ≤ 1`; bottom `s=0` (all corners), free surface `s=1`.

```
DtoN_phys[φ](x) = (1/M) · DtoN_can[φ](ξ),   M = |dZ/dw| = |J|^(1/2),  H_can = 1
f'(w) = C · Π_k [ sinh( (π/2)(w − ξ_k) ) ]^{β_k},   β_k = ±1/2
```

Key points (all confirmed numerically):
- **`sinh`, not `tanh`.** `tanh((π/2)(w−ξ_k))` has a pole at `w = ξ_k + i` — exactly on the
  free surface, where `M` lives. `sinh` vanishes at bottom corners, stays regular on the surface.
- Σβ_k = 0 for a closed skyline ⇒ product bounded, `|f'| → C` at both ends ⇒ **C = far-field
  depth**, no exponential end factor needed (equal-depth case).
- `M` must be evaluated **on the undisturbed free surface** — this is why `xiN` is nonuniform
  while `xi` is uniform. Matches the paper (its `|dZ/dw|² = |J| = M²`).
- Canonical FFT grid must be **periodic** (endpoint excluded), spanning the full canonical
  period. Using `linspace` (both endpoints) broke the spectral operator badly.
- **Periodic** cubic splines for `A1` (≈10× more accurate than natural here).
- `f'` evaluated in **log space** (`Σ β_k · log sinh`) — plain `sinh` overflows for widely
  separated prevertices.

## What is validated

| Check | Result |
|---|---|
| Gauss–Jacobi on singular integrands | exact, ~1e-14 |
| Flat skyline → flat DtoN | 2.6e-5 at N=256, **4th-order convergence** (÷8 per doubling) |
| Parameter problem, moderate geometry | residual 1.7e-15, corners to 1.6e-15 |
| Inverse map `x(ξ)` monotone + round trip | 2.2e-16 |
| Runs in HQA solver, geometry active | yes, stable |

## The blocker: prevertex crowding

Solver works for **shallow barriers** (barrier/depth ratio tested to 50, residual 1.9e-13).
It fails for **deep wells**. Far field 0.5, barriers 0.02, varying central well:

| well depth | residual | min prevertex gap |
|---|---|---|
| 1.0 | 8.9e-14 | 2.2e-01 |
| 1.5 | 1.9e-14 | 4.6e-02 |
| 2.0 | 3.5e-14 | 9.5e-03 |
| **3.0** | **9.8e-03 ✗** | **1.1e-06** |

Gaps collapse exponentially; prevertices merge in double precision.
**The target geometry uses exactly 3.0** — just past the edge.

```python
pool_params = [1.2, 1.0, 1.2,   # Lw1 Lw2 Lw3
               0.4, 0.4,        # Ls1 Ls2
               0.5, 3.0, 0.5]   # hw1 hw2 hw3
```

## Comparison with the supplied matrices: reason 2 is now RESOLVED

1. **Can't solve their geometry** (crowding, above). Still open.
2. ~~**Can't confidently reconstruct their domain.**~~ **Reconstructed — see below.**

### CORRECTION (2026-10-28): their domain *is* reconstructable, and it is the three-cavity pool

The earlier reading inspected `M` in the **canonical** coordinate `xi`. In that
coordinate the conformal map compresses all three cavities into a narrow region
near `xi = 0`, so what looks like "plateaus of 0.02 and 0.04 plus a 0.50 spike"
is really: the outer shelf (0.02), the two sills (0.04), and all three cavities
squeezed together (the "spike").

The map is recoverable from `A1` itself. `A1` is `(257, 2048)` of cubic-spline
weights and its columns are a partition of unity (verified: every column sum is
1.0000), so the physical point canonical node `j` came from is just

    x(xi_j) = sum_i A1[i, j] * x_i

Resampling `M` onto the physical grid and using `h = H_can * M` (the code divides
by `M` after the canonical DtoN, which fixes `M = dx/dxi`) gives, for `H_can = 1`:

| region | recovered `h(x)` | `create_piecewise_pool` |
|---|---|---|
| shelf, `|x| > 2.1` | 0.0200 (uniform) | 0.0 |
| **side cavities** | smooth bowl, peak **0.4234 at x = -+1.4375** | 0.5 |
| sills, `|x| ~ 0.75` | 0.0400 | 0.0 |
| middle cavity | smooth bowl, peak 0.5016 at `x = 0` | 3.0 |

So the matrices **do** encode three cavities, at the right locations, separated
by real sills, on a shallow shelf, mirror-symmetric to 1.2e-7. The topology note
below is also resolved: their barriers are shallow-but-positive (0.04) rather
than zero-depth, so it *is* one connected layer, which is what `Skyline` needs.

### CORRECTION TO THE CORRECTION (2026-10-29): the depth ratio is not a mismatch either

The paragraph that used to stand here said the "depth ratio differs" -- 1.19
against the drawn 6.0 -- and that the cavities are "smooth bowls rather than
rectangular wells". Both readings were wrong, for one reason: **`h = H_can*M`
is the free-surface metric, not the bottom.**

- `M` is evaluated on the undisturbed free surface, `s = 1`, while every corner
  of the polygon sits on the bottom, `s = 0`. The harmonic extension across a
  full strip height smooths them, so `M` is analytic at the surface however
  sharp the bottom is. **A rectangular well must appear as a bowl.**
- A well deeper than it is wide **saturates**: the surface cannot feel past
  roughly one well-width down, so `M` stops growing with depth.

Both were checked by running our own `StripMap` on the drawn rectangular
skyline (barriers 0.02 / 0.04, sides 0.5, middle swept):

| drawn middle depth | 0.5 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|
| `M` in the middle | 0.424 | 0.498 | 0.501 | 0.501 | 0.501 |

against **0.5016** in the supplied matrices -- 0.04% at the drawn depth of 3.0.
The sills come out **0.0400** and the shelf **0.0200**, both to within 0.02%.
So the matrices *are* the drawn rectangular pool, and 1.19 is simply what 6.0
looks like after the metric saturates. No caveat about the ratio is warranted.

The one residual discrepancy is the **side** cavity: 0.4234 supplied against
0.4572 from a drawn depth of 0.5, which a drawn depth of ~0.45 would reproduce
(0.4242). Small, and unexplained.

Consequence for figures: draw the **rectangular** bottom as the geometry
(`common/geometry.py:rect_bottom`) and show `recovered_depth`
only as an explicitly-labelled metric overlay. Drawing the bowl *as the bottom*
is what produced this confusion twice.

Implemented in `common/geometry.py` (`recovered_depth`,
`cavity_centres`); run that file directly to reproduce the table.

One physical consequence worth carrying: with `k_F ~ 9.2`, `k_F*h = 3.9` inside a
cavity (deep, `tanh = 0.999`) but only `0.37` over a sill (`tanh = 0.36`), so the
sills are a strong barrier at every wavelength a droplet makes.

A separate caution found with this: the mapped DtoN is mirror-symmetric only to
**relative 1e-7..6e-6** (the flat operator is 5e-15), because the matrices are
stored as finite-digit text. Any symmetry diagnostic on the mapped pool has that
as its floor.

Note: `create_piecewise_pool` sets `y = 0` in the `Ls` gaps *and outside* `[x1, x6]` — i.e.
zero-depth barriers and surround, three isolated cavities. `Skyline` requires depth > 0
everywhere (one connected layer). Different topology.

**Compare at the DtoN level, never entrywise.** A strip map is unique only up to translation
and dilation along the strip, so matrix entries are gauge-dependent; the DtoN operator is not.

## Next steps (ranked)

1. **Get the supervisor's generating script.** Settles the normalization question and shows how
   crowding at depth 3.0 was handled. Cheapest path by far.
2. **Implement CRDT** (Driscoll–Vavasis cross-ratios + Delaunay triangulation) — the published
   fix for crowding; would reach 3.0 and beyond. Substantial work.
3. **Work at well depths ≤ 2.0**, where the solver is exact to ~1e-14. Not their exact setup,
   but fully trustworthy for studying wave/barrier interaction.

## Scope limits of `sc_stripmap.py`

- Equal far-field depths only (unequal needs the exponential end factor — raises, doesn't guess).
- Connected fluid layer only, depth > 0 everywhere.
- Accuracy limited by cubic-spline transfer ops (~1e-5 at N=256, 4th order); the SC map itself
  solves to ~1e-14.
- `solve()` prints a warning when the residual is large rather than silently returning a bad map.

## Files

- `sc_stripmap.py` — `Skyline`, `StripMap`, `make_mapped_pool`
- `SC_Mapping_Validation.ipynb` — all checks above, outputs baked in
- `HQA_V7.py` — solver; `Pool.dton()` is the mapped/flat branch point
- `HQA_Sanity_Checks.ipynb` — solver-level physics tests

## Separately: two solver bugs fixed earlier

- `Simulation.step` called `drops.update(dt, g_t)` but the signature needs `g_t_1` → crash.
- **All spectral operators used `fftfreq(N, d=(2*L)/N)`** — half the true wavenumber. Fixed to
  `d=L/N`. Dispersion then matches theory to 0.03%, viscous decay to `2νk²` at 0.00%.
  *Any results generated before this fix used the wrong wavenumber.*
