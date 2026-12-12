# Force law: `min(F_max, k·δ^(−n))` vs the linear spring

Two documents merged: the record (what was measured) and the argument (why it
settles the question). `PLAN.md` holds the predictions as written *before* the
data — including the two that turned out wrong.

Reproduce:
```
python experiments/force_law_experiment/force_law.py --t0        # conservation gate
python experiments/force_law_experiment/force_law.py --law all   # the sweeps
python experiments/force_law_experiment/plot_force_law.py        # the figures
```

---

# Part I — the record


Reproduce: `python experiments/force_law_experiment/force_law.py --law linear`
(or `--law capped --n 0.5`). Classifier self-test:
`python common/mode_classifier.py` → 14/14.

**Framing.** This model rests on many assumptions — 2D, linearised waves, a
lumped contact that does not resolve the contact-area nonlinearity. Where it
departs from Bush's regime diagram, that maps **where the model applies**; it is
not a verdict on the model. The answer may simply be that it does not reach
that velocity/parameter regime.

## Setup

Flat pool, `L=8`, `H=3`, `N=256`, `ν=0.2`, water bath (`σ=70`), 80 Hz drive,
`R = 0.5 mm`, `mode="real"`, contact time target 3 ms, released 500 µm up.

Our operating point sits on Bush's diagram almost exactly, by luck:
`Vi = ω√(ρa³/σ) = 0.672` against his sweet spot 0.65, and our measured
`γ_F/g = 4.144` against his 4.2. So the γ axis transfers nearly directly.

Backward compatibility held throughout: 19/19 on `test_droplet.py` and
bit-identical wave regression with `force_law="linear"` (the default).
`U = ∫F dδ` verified against numerical quadrature to ~1e-16, including across
`δ_c` and on the `n→1` logarithmic branch.

## Linear spring

| γ/g | our mode | Bush at Vi≈0.65 |
|---|---|---|
| 0.30–0.60 | no bouncing (floats) | coalescence |
| **0.75–1.50** | **(1,1)** | **(1,1)** (0.5–1.6) |
| 1.65 | (3,3) | (2,2) |
| 1.80 | (3,2) | (2,2) |
| 1.95–4.20 | chaos | (2,2)/(4,3)/(2,1)/walk |

**What works.** The (1,1) band is reproduced well, and the **first bifurcation
lands at γ ≈ 1.6, exactly where Bush has it**. Below γ ≈ 0.6 the droplet stops
bouncing where Bush has coalescence — right location, wrong mechanism: ours
settles into static equilibrium and floats, because the model has no air film
to drain.

**What does not.** Above the first bifurcation it goes (3,3) → (3,2) → chaos
and never produces a clean (2,2), (4,3) or **(2,1)**. Since a walker is a (2,1)
bouncer gone laterally unstable, **this is a direct explanation of the 0.2 cm/s
walking speed** measured earlier: the model never enters the mode walking
requires.

**A nuance worth keeping.** The impacts-per-drive-period ratio falls smoothly
from 1.00 to 0.32 as γ rises, passing through **0.49–0.51 across the walking
band** — the right average for (2,1). So the timescales are right; the motion
simply never phase-locks. Checked that this is not a classifier artifact:
loosening the closure tolerance from 0.12 to 0.45 still returns chaos at
γ = 3.60, 3.75, 3.90.

## Capped power law

**`n = 0.5`** (`F_max = 30.8 dyn/cm` = 4.2× weight from the Wagner 2π estimate,
`δ_c = 50 µm`, energy barrier infinite):

| γ/g | mode | note |
|---|---|---|
| 0.30–1.20 | chaos, ~2000 impacts in 2 s | chatter |
| 1.35 | (1,1) | |
| **1.50–1.80** | **(2,2)** | **matches Bush; linear gives (3,3)/(3,2)** |
| 1.95 | chaos | |
| ≥ 2.10 | sinks | |

**`n = 1.5`**: sinks at **every** γ, including 0.30.

**Reproduction note (added with the persisted sweeps).** Re-running the full
sweep confirms all of the above, with one wrinkle worth keeping: the
punch-through boundary for `n = 0.5` is not perfectly sharp. 13 of the 14
swept γ above 2.0 lose the droplet, and **γ/g = 2.55 survives as chaos**. That
is what a threshold crossed by a chaotic trajectory looks like, rather than a
clean bifurcation — the conclusion ("loses the droplet above γ ≈ 2") stands,
but "≥ 2.10 sinks" was too crisp. `n = 1.5` is uniform: 27 of 27 sink.

## The structural problem, and it is not the energy barrier

I expected the limit to be the finite energy barrier for `n > 1`. It is not —
`n = 1.5` fails at γ = 0.30 where the barrier (0.462 erg/cm) exceeds the release
energy (0.366).

The real limit is that **a decaying force law has an unstable equilibrium.**
Static balance needs `F(δ_eq) = mg`, giving

```
δ_eq = δ_c · (F_max/mg)^(1/n)
```

and there `dF/dδ < 0`: deeper means *less* force, so gravity wins and the
droplet runs away. Any impact reaching past `δ_eq` is unrecoverable. The linear
spring has `dF/dδ = k > 0`, so its equilibrium is stable.

Against a typical 250 µm impact depth:

| `n` \ `δ_c` | 20 µm | 50 µm | 100 µm | 200 µm |
|---|---|---|---|---|
| 0.25 | 6271* | 15676* | 31353* | 62705* |
| 0.50 | 354* | 885* | 1771* | 3541* |
| 1.00 | 84 | 210 | 421* | 842* |
| 1.50 | 52 | 130 | 261* | 521* |
| 3.00 | 32 | 81 | 161 | 323* |

(`δ_eq` in µm; `*` = survives a 250 µm impact.)

**So the tail is either not sampled or it is fatal.** Making it safe needs small
`n` and large `δ_c` — but large `δ_c` keeps the droplet inside the `F_max`
plateau, where the force is constant and `n` is unidentifiable. There is no
window in which the `δ^(−n)` tail is both reached and survivable.

## Verdict

**Where the capped law is more physical: exactly one place.** It produces a
clean **(2,2)** at γ = 1.50–1.80, matching Bush, where the linear spring gives
(3,3)/(3,2). That is a real win and it is presumably the speed-dependent
contact time doing its job — the mechanism was the right idea.

Everywhere else it is worse: high-frequency chatter at low γ (the plateau makes
the force jump 0 → `F_max` discontinuously at contact onset, an impulsive
contact), and loss of the droplet above γ ≈ 2 — which is precisely the band
where walking lives.

**Recommendation: keep the linear spring**, on the evidence we have. It
reproduces the (1,1) band and the first bifurcation location, it is stable, and
it conserves energy and momentum to ~1e-14 in `real` mode.

## What this does and does not say

It does **not** say the capped law is wrong as a description of the
kinematic-match force curve. That curve genuinely decays with depth, and the
expansion branch genuinely fits `δ^(−0.5)` at R² ≈ 0.99. What the test shows is
that a *decaying* law cannot serve as the interaction term in a bouncing model,
because the resting state it implies is unstable. Those are compatible: the
full solver never needs a resting state, since its droplet is always either
impacting or airborne.

Nor does it say the model reproduces walking. It does not, and now we know why:
it never reaches (2,1). Whether that is fixable within this model — and whether
the right place to look is the vertical force law at all, given the impact
ratio is already correct and only the phase locking fails — is open.


## The conservation gate (added after the fact)

`PLAN.md` pre-registered T0 — "if energy does not close, `U` and `F` are
inconsistent and every number downstream is meaningless" — but the original
sweep never ran it, so the "~1e-14" claim below was not reproducible from any
script. It is now `force_law.py --t0`, and it is deliberately **not** an
absolute tolerance on energy.

Momentum is a quadratic invariant the symplectic step preserves exactly, so it
is the sharp instrument and must sit at machine precision independently of dt.
Energy carries the usual shadow-Hamiltonian error, so the question is not "is
it small" but "does it **converge**" — a genuine `F`/`U` inconsistency would be
dt-independent, while integrator error falls as O(dt²).

```
             law  dt/dt0   max|dE|/E0  E ratio   max|dP|/P0
          linear    1.00    4.883e-05             1.085e-14
          linear    0.50    1.233e-05     3.96    1.736e-14
   capped  n=0.5    1.00    9.211e-03             3.255e-15
   capped  n=0.5    0.50    3.340e-03     2.76    1.550e-14
   capped  n=1.5    1.00    5.229e-03             8.215e-15
   capped  n=1.5    0.50    2.081e-03     2.51    1.286e-14
```

Both laws pass. The capped law's ~200× larger energy error is its
discontinuous `0 → F_max` jump at contact onset — an impulsive contact — and it
converges, so it is integrator error, not a leak.

**Conservation is therefore not why the capped law was abandoned.** That was
the first of two wrong predictions; the second was the finite energy barrier.
The actual reason is the unstable resting state, below.

---

# Part II — the argument

Distilled from Part I (the data) and from `ghost_method_experiment/RESULTS.md`
(the contact-mode question). This part is the argument, not the record.

---

## The verdict

**Keep the linear spring.** Not as a fallback, and not because the alternative
was hard to implement — but because three independent lines of evidence point
at it, and the alternative fails for a structural reason that no amount of
parameter tuning reaches.

---

## 1. The full solver's own aggregate behaviour says "linear"

This is the strongest argument, and it comes from the kinematic-match data, not
from our reduced model.

Across a 7× range of impact speed (D=1, R=R₀, `√We_s` = 0.1/0.4/0.7), the full
solver gives

```
δ_max ~ v^(+1.000)
t_c   ~ v^(+0.152)
```

For `F ∝ δ^n`, `δ_max ~ v^(2/(1+n))`. The measured exponent of **exactly 1.000
is the linear-spring signature** — `n = 1` is the unique value that gives it.
Three routes to the effective exponent:

| route | implied `n` |
|---|---|
| `δ_max` scaling | **+1.001** |
| `t_c` scaling | +0.736 |
| the notebook's own pooled dynamics calibration | +0.775, +0.761 |

All positive, all near 1, none anywhere near negative. The per-case negative
exponents in §7 of the notebook are 2 parameters fitted to 2 targets at cost
~1e-30 — exactly determined, zero degrees of freedom. They are an inversion,
not a fit, and the over-determined pooled fit (2 parameters, 12 targets)
reverses their sign.

**So the thing we are trying to approximate already behaves, in aggregate, like
a linear spring.**

---

## 2. What the linear spring actually reproduces

It is not merely "not falsified". It gets real structure right:

- The **(1,1) band** at γ/g = 0.75–1.50, against Bush's 0.5–1.6.
- The **first bifurcation at γ ≈ 1.6** — the location where (1,1) loses
  stability — essentially exactly.
- Below γ ≈ 0.6 it stops bouncing where Bush has coalescence. Right location,
  wrong mechanism: ours settles into a stable static equilibrium and floats,
  because the model has no air film to drain. That is an honest, understood
  gap, not a surprise.

And in `real` contact mode it conserves energy **and** momentum to ~1e-14,
which matters because conservation is what lets us trust everything else.

---

## 3. Why the capped law fails, and why it is not fixable by tuning

The capped law won exactly one band — a clean **(2,2) at γ = 1.50–1.80**, where
linear gives (3,3)/(3,2). The mechanism behind that win is real: a
speed-dependent contact time changes which mode locks. The idea was sound.

But a decaying force law has **no stable resting state**. Static balance needs
`F(δ_eq) = mg`, and for a decaying `F` that equilibrium sits where

```
δ_eq = δ_c · (F_max/mg)^(1/n)        with  dF/dδ < 0
```

Deeper means *less* force, so gravity wins and the droplet runs away. Any impact
reaching past `δ_eq` is unrecoverable. The linear spring has `dF/dδ = k > 0`,
so its equilibrium is stable and it always catches the droplet.

**This is a category property, not a parameter.** To push `δ_eq` beyond a
typical 250 µm impact you need small `n` *and* large `δ_c` — but large `δ_c`
keeps the droplet inside the constant-force plateau, where the force is `F_max`
and `n` is unidentifiable. There is no window in which the `δ^(−n)` tail is both
reached and survivable. Observed consequence: `n = 0.5` loses the droplet above
γ ≈ 2.0, and `n = 1.5` loses it at *every* γ including 0.30.

Losing the droplet above γ ≈ 2 is disqualifying on its own, because that is
precisely the band where walking lives (γ/γ_F ∈ [0.79, 1.0]).

---

## 4. This does not contradict your force curves

The kinematic-match force genuinely decays with depth, and the expansion branch
genuinely fits `δ^(−0.5)` at R² ≈ 0.99. Both things are true at once:

> The full solver never needs a resting state — its droplet is always either
> impacting or airborne. A bouncing model does need one, because between
> impacts at low γ the droplet must be *held up*.

A decaying law is a fine description of the force *during* an impact and an
impossible one for the contact element in a bouncer. The two requirements are
different, so there is no contradiction to resolve.

The same distinction explains the apparent conflict in the exponents: the
pointwise instantaneous force decays (`δ^(−0.5)`), while the *effective* law
that reproduces the integral properties of a whole bounce is `δ^(+0.75…1.0)`.
Different questions, different answers, both correct.

---

## 5. What is actually broken — and it is probably not the force law

The model does not walk. It never produces (2,1), and a walker is a (2,1)
bouncer gone laterally unstable, so that fully explains the 0.2 cm/s.

But the failure has a specific signature. The impacts-per-drive-period ratio
falls smoothly from 1.00 to **0.49–0.51 across the whole walking band** — which
is the correct average for (2,1). Checked that this is not a classifier
artifact: loosening the closure tolerance from 0.12 to 0.45 still returns chaos.

**So the vertical timescales are already right; what fails is the phase
locking.** If the contact law were the problem, the timescales would be wrong.
They are not.

That points away from the force law and toward the wave coupling. In Bush's
system the (2,1) lock is mediated by the droplet landing in phase with the
subharmonic Faraday wave it created — the locking is a *wave* phenomenon, not a
property of the bounce in isolation. And we independently know our wave coupling
is compromised in 2D, where radiated waves do not spread (no `1/√r` decay), so
radiation damping is systematically too strong.

### The experiment that would localise this

Run the droplet on a **frozen** surface — shaking on, but the wave field not
responding to the droplet — and classify the modes. If it locks cleanly into
(1,1) → (2,2) → (2,1) there but not with feedback, then the contact law and the
vertical dynamics are both fine and the wave coupling is what breaks locking.
Cheap, and it settles whether any further force-law work is worth doing.

---

## 6. When to revisit this

The verdict is "linear, on the evidence we have", and the evidence has limits
worth naming:

- Everything here is one droplet size (`Vi = 0.672`), one contact time (3 ms),
  one release height, on a flat pool. The grid floor (`R > 1.5·dx`) prevents
  going below `Vi ≈ 0.61` at `N = 256`; `N = 512` would open the axis.
- Neither law captures the **hysteresis** — the force is genuinely two-valued in
  δ, with the expansion branch at `n ≈ −0.5` and contraction at `n ≈ −1.5`.
  Linear is not exempt from this; it simply fails differently.
- If the frozen-surface test shows the vertical dynamics *are* the problem after
  all, the next candidate is not another power of δ but a **rate-dependent**
  law — the kinematic-match data showed that dividing by `δ̇²` collapses the
  six cases from 2420% spread to 129%, a 19× improvement, which is far larger
  than anything a different δ exponent buys.

Nothing here says the linear spring is *right*. It says it is the best-supported
choice available, that the specific alternative tested fails structurally, and
that the next real gain is more likely in the wave coupling than in `F(δ)`.
