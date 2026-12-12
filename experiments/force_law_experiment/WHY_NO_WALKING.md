# Why the model does not walk — it is not the force law

The frozen-surface test, and what it found. Reproduce with
`python experiments/force_law_experiment/force_law.py --law linear --frozen`
against the same sweep without `--frozen`.

---

## The result in one line

**The vertical dynamics can lock into (2,1). The wave field destroys it. And
the reason is a damping artifact, not the contact law.**

---

## 1. The test

Run the droplet with shaking on but the wave field not responding to it, so it
bounces on a flat non-moving surface in the shaking frame. Removing the wave
also removes its dissipation — normally ~half the impact energy — so the frozen
spring was re-calibrated numerically (`least_squares` on `k` and `c`) to match
the coupled case in **both** properties that govern phase locking:

```
restitution  e   = 0.4764      matched to 0.00%   (k = 7156.6)
contact time t_c = 3.500 ms    matched to 0.00%   (c = 3.3522)
```

Two notes on that calibration, because the obvious shortcuts are both wrong
here. The analytic `ζ → e` formula fails because the `max(F,0)` clamp ends
contact early rather than at `δ = 0`. And the two-body estimate `e = 0.356` is
itself off, because `t_c = 3 ms` exceeds the wave-escape time `s/c_min = 1.75
ms`. The measured coupled value is 0.476.

So the wave field is the only thing taken away.

## 2. Frozen locks; coupled does not

| γ/g | coupled | **frozen** | Bush |
|---|---|---|---|
| 0.90–1.35 | (1,1) | (1,1) | (1,1) |
| 1.50 | (1,1) | **(2,2)** | (1,1) |
| 1.65 | (3,3) | **(2,2)** | (2,2) |
| 1.80 | (3,2) | (3,2) | (2,2) |
| 1.95–2.10 | chaos | chaos | (2,2) |
| **2.25** | chaos | **(2,1)** | (2,2) |
| 2.40–4.20 | chaos | chaos | (2,1)/walk |

The frozen surface traverses **(1,1) → (2,2) → (2,1)** — the walker route. The
coupled case reaches (1,1), then goes to chaos and **never produces (2,1)
anywhere**. Since a walker is a (2,1) bouncer gone laterally unstable, that is
the whole explanation of the 0.2 cm/s.

## 3. It is not the self-crater

The obvious suspect was that in `real` mode the droplet reads its own crater,
so the surface it sees varies with impact strength. Testing it refutes it:

| γ/g | real | ghost | η_read std at touchdown, real | ghost |
|---|---|---|---|---|
| 1.50 | (1,1) | chaos | 13.6 µm | 66.7 µm |
| 2.25 | chaos | chaos | 23.8 µm | 43.9 µm |
| 3.30 | chaos | chaos | 29.3 µm | 96.5 µm |

Ghost mode — which removes the self-crater — is **worse everywhere**, with 2–3×
the touchdown jitter. The self-crater is negative feedback (deeper impact →
deeper crater → smaller `δ` → less force) and is *stabilising*. Removing it
makes things worse, which also fits ghost's known energy injection.

## 4. What it actually is: long waves are undamped

Bush: a (2,1) walker "bounces in synchrony with its **monochromatic** Faraday
wave field." Ours is not monochromatic:

| γ/g | peak mode | Faraday share (n=12) | top three modes |
|---|---|---|---|
| 1.50 | **1** | 0.8% | (1, 32%), (2, 20%), (3, 14%) |
| 2.25 | **1** | 10.4% | (1, 21%), (2, 13%), (11, 11%) |
| 3.30 | 11 | 16.2% | (11, 20%), (12, 16%), (1, 13%) |
| 4.05 | 11 | 13.2% | (11, 48%), (12, 13%), (8, 5%) |

At low and mid γ the field is dominated by **box mode 1** — a domain-scale
sloshing mode, wavelength 8 cm, nothing to do with the Faraday wavelength.

The cause is the viscous model. Damping goes as `2νk²`, so:

| mode | λ | `2νk²` | decay time | left after 2 s |
|---|---|---|---|---|
| 1 | 8.00 cm | 0.25 /s | 4.05 s | **61%** |
| 3 | 2.67 cm | 2.22 /s | 0.45 s | 1.2% |
| 12 (Faraday) | 0.67 cm | 35.5 /s | 0.028 s | ~0% |

**Mode 1 is 144× less damped than the Faraday mode.** Every impact pumps it and
it never clears, so it accumulates into a slowly sloshing background that moves
the surface under the droplet by 14–30 µm from one touchdown to the next —
comparable to the static compression `mg/k = 13 µm`. That jitter in each
bounce's initial condition is what prevents phase locking. On the frozen
surface the jitter is exactly zero, and the lock appears.

A second, smaller contributor: `k_F·L/2π = 11.69`, so the Faraday wavenumber
falls *between* box modes 11 and 12 (2.7% mismatch) and its energy splits
between them instead of concentrating in one.

---

## 5. What this means

**The force law was never the bottleneck.** The vertical dynamics, with a plain
linear spring, reproduce the walker mode sequence as soon as the wave field
stops jittering the touchdown height. That is a further reason to keep the
linear spring: the thing we were trying to fix by changing `F(δ)` lives
somewhere else.

**The fix is in the damping model, and it is specific.** `2νk²` is the
weakly-viscous bulk result and is correct for the Faraday mode, but it gives
essentially no damping at domain scale. Candidates, cheapest first:

1. **Add a low-k damping floor** — a Rayleigh term `−α·φ` (or `−α·η`) with α
   chosen to damp mode 1 on a bounce-period timescale while leaving the Faraday
   mode's `2νk²` untouched. One line, and physically defensible: real baths lose
   long-wave energy to the container walls and meniscus, which a periodic
   domain with bulk-only viscosity cannot represent.
2. **Choose `L` so `k_F·L/2π` is an integer**, removing the 11/12 energy split.
   `L = 8.21 cm` would put it exactly on mode 12.
3. **A larger domain**, so mode 1 is further in wavelength from anything the
   droplet forces — but this scales badly and does not fix the damping.

Worth doing (1) and (2) together and re-running this sweep. If the coupled case
then produces (2,1), the walking question reopens with the linear spring intact.

## 6. What this does not establish

The frozen surface is not a physical system — it is a diagnostic. Showing the
vertical dynamics *can* lock says the contact law is adequate for that job; it
does not say the model will walk once the damping is fixed, because walking also
needs the horizontal wave force, which is separately compromised in 2D (no
`1/√r` spreading, so radiation drag is too strong).

Two independent problems, then, and this test separates them: a **damping**
artifact blocking the vertical lock, and a **dimensionality** limit on the
horizontal drive. Only the first looks cheaply fixable.
