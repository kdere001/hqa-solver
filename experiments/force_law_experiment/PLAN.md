# Does `F = min(F_max, k·δ^(−n))` beat the linear spring?

## Goal

Build a bouncing-droplet model that reproduces known walker phenomenology —
concretely, a droplet walking at roughly constant horizontal speed at a given
bath frequency and amplitude. The contact force is the free choice. The
candidate is `F = min(F_max, k·δ^(−n))`, motivated by the kinematic-match
solver's actual `F(δ)`, with `F_max` estimated from the Wagner value `2π`.
**If the linear spring turns out to be good enough, we use the linear spring.**

## Settings fixed by the physical setup

- **Bath stays water, `σ = 70`.** The oil is in the droplet (non-wetting,
  non-coalescing), not the bath. Every existing measurement therefore stays
  valid — the Faraday thresholds, the added-mass numbers, the conservation
  battery.
- **`F_max` is a constant for the whole run**, not updated per impact:
  `F_max = 2π·ρ·R·v²` with `v = sqrt(2·g·h)` from the release height (or the
  height the droplet settles to, if it converges to one).
- **No `s(δ)`.** The kernel width stays fixed.

## What the kinematic-match data already predicts

This matters because it makes the test falsifiable before it is run. Three
cases differ *only* in impact speed (D=1, R=R0, `√We_s` = 0.1/0.4/0.7, a 7×
speed range). I checked that `V_CGS` and `T_CGS` in `core.py` depend only on
`r` and the fluid — **not** on `v0` — so nondimensional durations are
proportional to dimensional ones across those three and the scalings are
meaningful:

```
contact time    t_c   ~ v^(+0.152)
max deflection  δ_max ~ v^(+1.000)
```

For `F ∝ δ^n` the frozen-fluid scalings are `t_c ~ v^((1−n)/(1+n))` and
`δ_max ~ v^(2/(1+n))`, giving:

| candidate | predicted `t_c` exponent | error vs measured +0.152 |
|---|---|---|
| **linear, `F ∝ δ`** | 0.000 | 0.152 |
| `F ∝ δ^(+0.75)` | 0.143 | **0.009** |
| capped power, plateau (`F = F_max`) | 1.000 | 0.848 |
| capped power, tail `F ∝ δ^(−0.3)` | 1.857 | 1.705 |
| capped power, tail `F ∝ δ^(−0.5)` | 3.000 | 2.848 |

Inverting the measurements for the exponent:

| route | implied `n` |
|---|---|
| `t_c` scaling | **+0.736** |
| `δ_max` scaling | **+1.001** (exactly the linear-spring value) |
| notebook's pooled dynamics calibration | **+0.775**, +0.761 |

**So the falsifiable prediction is: the capped-power law will do markedly worse
than linear on both scalings — off by 12–20× in the `t_c` exponent — while the
linear spring already gets `δ_max` exactly right and `t_c` to within 0.15.**

If the test contradicts this, my reading of the data is wrong and that is the
most valuable outcome available.

### Why this is not in conflict with the force curves

The expansion branch genuinely fits `δ^(−0.5)` at R² ≈ 0.99, and the force
genuinely decays with depth. That is the *instantaneous, pointwise* force. The
scalings above are *integral* properties of a whole bounce, dominated by the
full trajectory including the contraction branch where the force collapses. A
law that reproduces the integrals need not match the pointwise curve, and
vice versa. Both facts are true; they are measuring different things.

## Anchors

**Internal (no external data needed)** — the kinematic-match scalings above.
These are quantitative, already in hand, and sufficient for T1.

**External (needs the Bush values you are sending)** — bouncing-mode
transitions, walking onset, walking speed. T2 and T3 are parameterised on these
and stay blocked until they arrive.

**Caveat to carry into any "reproduces the known walker" claim**: the canonical
walker experiments use silicone oil for *both* droplet and bath. Our bath is
water. So the target is the **qualitative** phenomenology — constant-speed
walking, period-doubled bouncing, mode transitions — not Bush's specific
numbers for speed or threshold.

## Tests

**T0 — conservation gate.** Implement the law with its *matching* potential
`U(δ) = ∫F dδ`, and re-run the energy and momentum diagnostics from
`experiments/ghost_method_experiment/conservation.py` in `real` mode. The linear law conserves both to ~1e-14; the
new one must too. **If energy does not close, `U` and `F` are inconsistent and
every number downstream is meaningless.** This catches exactly the mistake a new
force law invites, and it costs nothing because the machinery exists.

**T1 — the scaling test. The sharpest discriminator, and it needs no Bush
data.** Drop the droplet onto a quiescent bath over a 7× range of impact
speeds, measure `t_c(v)` and `δ_max(v)` with the existing sub-step `δ=0`
crossing interpolation, and fit the exponents. Compare linear, capped-power
(sweeping `n` and `F_max`), and `δ^(+0.75)` against the measured +0.152 /
+1.000. Report `δ_max/δ_c` per run — if the dynamics never leave the `F_max`
plateau, `n` is unidentifiable and the run must be excluded, not averaged in.

**T2 — bouncing modes under shaking.** At fixed drive, sweep `Γ/Γ_F` and
classify the bouncing mode by the impact-time sequence. A walker needs the
period-doubled (2,1) mode. Does either law produce it, and over what `Γ` window?

**T3 — walking.** Launch with a small `vx` and ask whether the horizontal speed
settles. **Expect this to be hard for reasons that are not the force law**: we
already measured ~0.2 cm/s against an experimental 1–2, and attributed it to 2D
overstating wave radiation. So T3 may fail to discriminate. If neither law
walks, that is itself the result — the force law is not the bottleneck — and T1
still decides the question.

## Where the capped law could still win

Stated now so the test is fair rather than set up to confirm T1:

1. **A coalescence threshold.** For `n > 1` the law has a finite energy barrier
   `W = F_max·δ_c·[1 + 1/(n−1)]`, so above a critical impact speed the droplet
   punches through. The linear spring always stops the droplet and can never
   produce coalescence. If reproducing bouncing-vs-coalescence matters, only the
   capped law can do it. Test: measure the critical speed, compare to `W`.
2. **A bounded peak force.** In a strongly shaken bath, impacts are violent;
   the linear spring's peak force grows without limit with impact speed, while
   the capped law saturates at the Wagner value. This could change mode
   selection at high `Γ` even if T1 favours linear.
3. **Hysteresis.** Neither law captures it. Worth recording how large the error
   is for both, rather than implying linear is exempt.

## Files

- `HQA.py` — `ContactModel` gains `force_law` ("linear" | "capped_power"),
  `F_max`, `delta_c`, `n`; `update_forces` and `DropSystem.energy` branch on it.
  **Default stays `"linear"`**, verified by re-running `test_droplet.py` (19/19)
  and the bit-identical wave regression, not assumed.
- **New** `experiments/force_law_experiment/force_law.py` — the battery, same shape as
  `experiments/ghost_method_experiment/conservation.py`; imports its conservation diagnostics rather than
  re-deriving them.
- **New** `force_law_experiment/fig_force_law.pdf`, and a results section.

## Verification

1. Backward compatibility first: 19/19 and bit-identical regression before any
   new-law number is quoted.
2. T0 is the gate. Check momentum as well as energy — it caught hybrid 50×
   more sensitively.
3. Independently integrate `F(δ)` numerically and compare against the
   closed-form `U` at several `δ`, across `δ_c` and at `n = 1` where the form
   becomes logarithmic. An error here is invisible in the dynamics but destroys
   T0.
4. Punch-through must be detected and labelled, never allowed to produce NaNs
   that silently contaminate a fit.
5. Report the fitted exponents with their uncertainty, and state plainly whether
   the T1 prediction above held.
