# Capped power-law contact force — a negative result

**Verdict: keep the linear spring. A decaying force law has an *unstable*
resting state, so the droplet sinks — and that is a category property, not a
parameter that can be tuned.**

<p align="center">
  <img src="fig_force_law.png" width="100%">
</p>

## The question

The contact force is modelled as a linear spring, `F = kδ`. Is that too simple?

It looks like it should be. Solving the impact of a rigid cylinder onto a deep
bath gives a force that is genuinely two-valued in `δ` — the compression and
expansion phases differ, because the contact area changes during the impact.
The expansion branch fits `δ^(-0.5)` at R² ≈ 0.99. So the natural replacement
is a decaying power law, capped so it stays finite at contact onset:

```
F(δ) = F_max                     δ ≤ δ_c
     = F_max (δ/δ_c)^(-n)        δ > δ_c
```

`F_max` comes from the Wagner estimate `2π ρ R v²` with `v = √(2 g h₀)`, giving
**30.8 dyn/cm = 4.2× the droplet weight** for our parameters. Fixed per run,
not updated per impact.

## Two predictions, both wrong

Recording these matters more than recording the outcome. They are in `PLAN.md`,
written before the data.

**1. I expected it to fail a conservation test. It does not.** The whole
coupling comes from one potential `U(δ) = ∫F dδ`, so the variational structure
carries over to *any* force law provided the implemented `U` matches the
implemented `F`. Checked rather than assumed — `U` agrees with quadrature to
~1e-16, including across `δ_c` and on the logarithmic `n→1` branch:

```
T0  gamma=0, nu=0, no air drag, vx0=3 cm/s
             law  dt/dt0   max|dE|/E0  E ratio   max|dP|/P0
          linear    1.00    4.883e-05             1.085e-14
          linear    0.50    1.233e-05     3.96    1.736e-14
   capped  n=0.5    1.00    9.211e-03             3.255e-15
   capped  n=0.5    0.50    3.340e-03     2.76    1.550e-14
   capped  n=1.5    1.00    5.229e-03             8.215e-15
   capped  n=1.5    0.50    2.081e-03     2.51    1.286e-14
```

Momentum sits at ~1e-14 for both laws *independently of dt*, and the energy
error converges as O(dt²). The capped law's ~200× larger energy error is its
discontinuous `0 → F_max` jump at contact onset — an impulsive contact, hard on
a symplectic step — not a leak. **Conservation is not why it was abandoned.**

**2. I expected the limit to be the finite energy barrier for `n > 1`.** Also
no. `n = 1.5` fails at γ/g = 0.30, where the barrier (0.462 erg/cm) comfortably
exceeds the release energy (0.366 erg/cm).

## The real limit

A bouncing model needs a static balance: somewhere `F(δ_eq) = mg`. For a
decaying law,

```
δ_eq = δ_c (F_max/mg)^(1/n)      and there   dF/dδ < 0
```

**Deeper means *less* force.** Past `δ_eq` gravity wins, the droplet goes
deeper, the force drops further, and it runs away. Any impact reaching past
`δ_eq` is unrecoverable. The linear spring has `dF/dδ = k > 0`, so its
equilibrium is stable and it always catches the droplet.

That is panel (a) of the figure above, and it is the whole argument: the linear
spring crosses the weight line **from below**, both capped laws cross it **from
above**.

| | δ_eq | outcome |
|---|---|---|
| linear | 13 µm (stable) | catches the droplet at every γ |
| capped `n = 1.5` | 130 µm | **sinks at every γ**, including 0.30 |
| capped `n = 0.5` | 886 µm | survives low γ, **sinks above γ/g ≈ 2.0** (13 of the 14 swept values above 2.0; γ=2.55 survives as chaos) |

Losing the droplet above γ/g ≈ 2 is disqualifying on its own: that is precisely
where walking lives (γ/γ_F ∈ [0.79, 1.0]).

The band is measured: over the γ sweep the linear spring's own penetration
depth runs **103 µm at γ/g = 0.30 to 439 µm at 4.20** (median 163 µm), which is
the shaded strip in panel (a). It straddles the `n=1.5` crossing and falls well
short of the `n=0.5` one — exactly the ordering of the two outcomes. It orders
them rather than predicting the crossing: a decaying law is softer at depth, so
the same impact energy pushes further, which is why `n=1.5` already sinks at
γ/g = 0.30 where the linear spring only reaches 103 µm.

**And it cannot be tuned away.** Pushing `δ_eq` deeper needs small `n` and
large `δ_c` — but a large `δ_c` keeps the droplet inside the `F_max` plateau,
where the force is constant and `n` is unidentifiable. Worse, the depth that
must be survived is not fixed: it grows with the shaking, so a pair `(n, δ_c)`
safe at γ/g = 1 is fatal at γ/g = 3. Panel (b) is that plane, with the
depth-to-survive contours. There is no window in which the `δ^(-n)` tail is
both reached and survivable.

## Where the capped law did win

One place, and it is real. It produces a clean **(2,2)** over γ/g = 1.50–1.80,
matching Bush, where the linear spring gives (3,3)/(3,2). The mechanism — a
speed-dependent contact time changing which mode locks — was the right idea.

<p align="center">
  <img src="fig_modes.png" width="100%">
</p>

Everywhere else it is worse: high-frequency chatter at low γ from the same
discontinuous onset, and loss of the droplet in the walking band.

## This does not contradict the force curves

The cylinder-impact curve genuinely decays, and its expansion branch genuinely
fits `δ^(-0.5)`. Both are true at once, because they answer different
questions:

> The full impact solver never needs a resting state — its droplet is always
> either impacting or airborne. A *bouncing* model does need one, because
> between impacts at low γ the droplet must be held up.

The same distinction resolves the exponents: the pointwise instantaneous force
decays as `δ^(-0.5)`, while the *effective* law reproducing the integral
properties of a whole bounce goes as `δ^(+0.75…1.0)`. Independently, across a
7× range of impact speed the full solver gives `δ_max ~ v^(1.000)`, and since
`F ∝ δ^n` implies `δ_max ~ v^(2/(1+n))`, an exponent of exactly 1.000 is the
linear-spring signature.

## Reproduce

```bash
python common/mode_classifier.py      # 14/14 classifier self-test
python experiments/force_law_experiment/force_law.py --t0       # the conservation gate
python experiments/force_law_experiment/force_law.py --law all  # ~10 min, writes sweep_*.npz
python experiments/force_law_experiment/plot_force_law.py       # both figures
```

`--law all` runs the gate first. Panel (a) and (b) of `fig_force_law` are
analytic and need no sweep; `fig_modes` reads the `.npz`.

## Files

| file | role |
|---|---|
| `force_law.py` | the sweep harness and the T0 conservation gate. Writes `sweep_*.npz`. |
| `mode_classifier.py` | Bush (m,n) mode classifier, with a 14-case self-test. |
| `plot_force_law.py` | both figures. |
| `PLAN.md` | **the pre-registration** — predictions as written before the data, including the two wrong ones. |
| `RESULTS.md` | the record and the argument. |
| `WHY_NO_WALKING.md` | the coda: it was not the force law either. |

## And it was probably never the bottleneck

The model does not walk, and the force law was the natural suspect. It is not.
The impacts-per-drive-period ratio already passes through **0.49–0.51 across
the whole walking band** — the correct average for the (2,1) mode a walker
needs. The vertical timescales are right; only the phase locking fails, and if
the contact law were the problem the timescales would be wrong. On a frozen
surface the vertical dynamics lock into (2,2) and then (2,1) cleanly. See
`WHY_NO_WALKING.md`: the next place to look is the wave coupling and its
damping, not `F(δ)`.

## Limits

One droplet size (`Vi = 0.672`), one contact time (3 ms), one release height,
flat pool. Neither law captures the **hysteresis** that motivated the exercise;
the linear spring is not exempt, it simply fails differently. If the vertical
dynamics do turn out to be the problem, the next candidate is not another power
of δ but a **rate-dependent** law — dividing by `δ̇²` collapses the six
cylinder-impact cases from a 2420% spread to 129%, far more than any δ exponent
buys.
