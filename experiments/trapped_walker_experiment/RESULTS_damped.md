# Walker-like damping and contact drag on the free-bouncing droplet: results

Script: `experiments/trapped_walker_experiment/damped_bounce.py`. Outputs: `damped_mode_*.npz`
(single droplet) and `damped_trap_*.npz` (two droplets). Silicone parameters
(R = 0.035, ρ_d = ρ = 0.949, σ = 20.6, ν = 0.16), Galerkin mapped pool, 80 Hz,
mode "real", Stokes air drag, linear spring k = μ(π/t_c)², DT = 3.125e-5 s.
Γ_F = 5.4199 (`silicone_thresholds.json`).

## 1. What was added, and how

**Vertical damping.** This uses the existing `ContactModel.c`, unchanged. Reading
`DropSystem.update_forces` shows that the dashpot acts only while δ > 0. It acts
on the *relative* velocity dδ/dt = (read η_t + v_x η_x) − v_y. The total force
kδ + c dδ/dt is clipped at 0, so the dashpot never pulls. The dashpot force
enters the pressure, so it also pushes the fluid. The setting is
c = 2ζμω₀ with ω₀ = π/t_c, using the reduced mass μ = m m_a/(m+m_a). The table
below gives the dry restitution for the clipped reduced-mass oscillator on a
rigid surface (`--edry`). It does not depend on t_c.

| ζ | 0 | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 1.0 |
|---|---|---|---|---|---|---|---|
| e_dry | 1.00 | 0.74 | 0.57 | 0.45 | 0.30 | 0.21 | 0.14 |
| contact / t_c | 1 | 0.94 | 0.89 | 0.84 | 0.77 | 0.71 | 0.64 |

**Contact drag.** `DampedDropSystem(DropSystem)` overrides `kick` and adds
−C√(ρR/σ) F_N v_x / m whenever F_N > 0. Here C = 0.17 and F_N is the value cached
by `update_forces`, the same explicit treatment as the slope force. For silicone,
C√(ρR/σ) = 6.83e-3 s/cm. Averaged over a bounce (⟨F_N⟩ = mg), the drag
coefficient is 0.0245 g/(s cm), 14× the Stokes air drag (0.0017). `HQA.py` was
not edited.

## 2. Mode table (single droplet at the right side-cavity floor x = 1.4375)

Each run is 4 s. The first 30% of impacts are discarded as transient. Labels
come from `mode_classifier.classify` on δ > 0 onsets ("ch" = chaos). The number
after each label is **f2**: the fraction of inter-impact intervals within
2 ± 0.25 drive periods (1.00 = a clean period-2 sequence). Full rows, including
impacts per period, per-flight apex and clearance, and x excursion, are in §5.

| t_c ms | drag | ζ | 2.00 | 2.50 | 3.00 | 3.50 | 4.00 | 4.30 | 4.40 | 4.50 | 4.60 | 4.75 | 4.90 | 5.10 | 5.20 | 5.30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Γ/Γ_F | | | 0.37 | 0.46 | 0.55 | 0.65 | 0.74 | 0.79 | 0.81 | 0.83 | 0.85 | 0.88 | 0.90 | 0.94 | 0.96 | 0.98 |
| 3.0 | on | 0.00 | ch 0.38 | ch 0.29 | ch 0.25 | ch 0.10 | ch 0.10 | ch 0.09 |  |  | ch 0.12 |  | ch 0.06 | ch 0.09 |  | ch 0.06 |
| 3.0 | on | 0.05 |  | ch 0.82 | ch 0.39 | ch 0.24 | ch 0.14 | ch 0.10 |  |  | ch 0.14 |  | ch 0.13 |  | ch 0.08 |  |
| 3.0 | on | 0.10 | (3,2) 0.00 | (2,1) 1.00 | (2,1) 1.00 | ch 0.40 | ch 0.23 | ch 0.14 |  |  | ch 0.17 |  | ch 0.08 | ch 0.12 |  | ch 0.16 |
| 3.0 | on | 0.15 |  | ch 0.01 | ch 0.40 | (2,1) 1.00 | (2,1) 1.00 | ch 0.24 |  |  | ch 0.16 |  | ch 0.19 |  | ch 0.12 |  |
| 3.0 | on | 0.20 | (2,2) 0.00 | (5,5) 0.00 | ch 0.05 | ch 0.43 | ch 0.71 | ch 0.69 |  |  | ch 0.31 |  | ch 0.22 | ch 0.07 |  | ch 0.09 |
| 3.0 | on | 0.30 | (1,1) 0.00 | (2,2) 0.00 | (2,2) 0.00 | ch 0.04 | ch 0.31 | ch 0.38 |  |  | ch 0.38 |  | ch 0.14 | ch 0.17 |  | ch 0.24 |
| 3.0 | on | 0.50 | (1,1) 0.00 | (1,1) 0.00 | (1,1) 0.00 | (2,2) 0.00 | ch 0.64 | ch 0.67 |  |  | ch 0.66 |  | ch 0.26 | ch 0.23 |  | ch 0.40 |
| 3.0 | on | 0.70 | (1,1) 0.00 | (1,1) 0.00 | (1,1) 0.00 | (1,1) 0.00 | (2,2) 0.00 | ch 0.00 |  |  | ch 0.10 |  | ch 0.36 | ch 0.59 |  | ch 0.40 |
| 3.0 | on | 1.00 | (1,1) 0.00 | (1,1) 0.00 | (1,1) 0.00 | (1,1) 0.00 | (1,1) 0.00 | (2,2) 0.00 |  |  | (4,4) 0.00 |  | ch 0.13 | ch 0.38 |  | ch 0.65 |
| 3.0 | off | 0.10 |  | (2,1) 1.00 | (2,1) 1.00 | ch 0.33 | ch 0.11 | ch 0.12 |  |  | ch 0.11 |  | ch 0.04 |  | ch 0.10 |  |
| 4.5 | on | 0.05 |  | ch 0.66 | ch 0.37 | ch 0.20 | ch 0.10 | ch 0.15 |  |  | ch 0.15 |  | ch 0.10 |  | ch 0.13 |  |
| 4.5 | on | 0.10 |  | (4,3) 0.33 | (4,2) 0.98 | ch 0.33 | ch 0.19 | ch 0.12 |  |  | ch 0.13 |  | ch 0.15 |  | ch 0.11 |  |
| 4.5 | on | 0.15 |  |  |  |  |  |  | ch 0.05 |  | ch 0.13 |  |  |  |  |  |
| **4.5** | **on** | **0.20** |  | (2,2) 0.00 | **(2,1) 1.00** | **(2,1) 1.00** | **(2,1) 1.00** | **(2,1) 1.00** | ch 0.82 | ch 0.34 | ch 0.05 | (3,1) 0.00 | ch 0.05 |  | ch 0.06 |  |
| 4.5 | on | 0.25 |  |  |  |  |  |  | ch 0.92 |  | ch 0.46 |  | ch 0.00 |  |  |  |
| 4.5 | on | 0.30 |  | (2,2) 0.00 | (2,2) 0.00 | ch 0.47 | (2,1) 1.00 | ch 0.64 |  |  | ch 0.34 |  | ch 0.11 |  | ch 0.13 |  |
| 4.5 | on | 0.50 |  | (1,1) 0.00 | (1,1) 0.00 | (2,2) 0.00 | ch 0.01 | ch 0.18 |  |  | ch 0.08 |  | ch 0.59 |  | ch 0.36 |  |
| 6.0 | on | 0.05 |  | (4,2) 0.87 | (5,2) 0.00 | ch 0.23 | (3,1) 0.00 | ch 0.22 |  |  | ch 0.14 |  | ch 0.12 |  | ch 0.14 |  |
| 6.0 | on | 0.10 |  | (2,1) 1.00 | (2,1) 1.00 | ch 0.35 | ch 0.23 | ch 0.17 |  |  | ch 0.08 |  | ch 0.13 |  | ch 0.12 |  |
| 6.0 | on | 0.20 |  | (2,2) 0.00 | (2,1) 1.00 | (2,1) 1.00 | (2,1) 1.00 | ch 0.60 |  |  | ch 0.12 |  | ch 0.20 |  | ch 0.17 |  |
| 6.0 | on | 0.30 |  | (1,1) 0.00 | (2,2) 0.00 | (2,2) 0.00 | ch 0.85 | ch 0.10 |  |  | ch 0.19 |  | ch 0.15 |  | ch 0.19 |  |
| 6.0 | on | 0.50 |  | (1,1) 0.00 | (1,1) 0.00 | (1,1) 0.00 | (2,2) 0.00 | ch 0.10 |  |  | ch 0.13 |  | ch 0.14 |  | ch 0.22 |  |

What the mode table shows:

* **Without damping (ζ = 0) the droplet is chaotic at every Γ.** This reproduces
  the earlier finding.
* **Damping produces a clean (2,1) mode**: exactly 0.500 impacts per drive
  period, f2 = 1.00, sub-mm flights. The widest band is **t_c = 4.5 ms,
  ζ = 0.2 (e_dry = 0.57)**: (2,1) for Γ = 3.0–4.3 (0.55–0.79 Γ_F), per-flight
  apex 0.36–0.55 mm (y − R), clearance above the local surface 0.49–0.77 mm.
  Other (2,1) bands: t_c = 3 ms, ζ = 0.1 at Γ 2.5–3.0; ζ = 0.15 at Γ 3.5–4.0;
  t_c = 6 ms, ζ = 0.2 at Γ 3.0–4.0.
* **No setting gives (2,1) above 0.79 Γ_F.** The band always ends in chaos
  between Γ = 4.3 and 4.4. Just above the edge (Γ = 4.4, ζ = 0.2 or 0.25), 82–92%
  of intervals are still period-2, but by Γ ≥ 4.6 (0.85 Γ_F), f2 ≤ 0.46
  everywhere. Stronger damping (ζ ≥ 0.3) moves the cascade up only by inserting
  (1,1) → (2,2), so it never yields (2,1). The target band 0.8–0.92 Γ_F is
  **not reached**.
* In the (2,1) band the droplet is a *bouncer* (x excursion ≤ 0.07 cm). In the
  chaotic region above it, the single droplet wanders. With t_c = 3 ms and
  ζ = 0.5 at Γ = 4.0–4.6, it **walks out of the cavity at 3–4 cm/s**, crosses
  the middle cavity and parks on the shallow shelf at x ≈ −2.4 (x ptp 3.8 cm).
* The drag does not change the vertical mode of a single droplet that is not
  moving (t_c 3 ms, ζ 0.1: same labels with drag on and off). It does cut the
  horizontal excursion at high Γ (x ptp at Γ = 4.6: 0.46 cm with drag vs 2.57 cm
  without; at Γ = 5.2: 0.95 vs 8.0).

## 3. Trapping census (two droplets, 10 s = 400 Faraday periods)

Setup: t_c = 4.5 ms, ζ = 0.2, droplets at x = ±1.4375, right droplet released
10% higher. "outside" means outside the droplet's *own* cavity, i.e. not in
0.9 < ±x < 2.1. "osc" is the x range in the second half. f2 is as in §2.
Apex is per flight. No run blew up.

| Γ | Γ/Γ_F | ζ | drag | drop | mode | imp/per | f2 | apex med | apex max | outside | x range | osc | rms vx |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4.300 | 0.79 | 0.2 | on | L | chaos* | 0.500 | 1.00 | 553 µm | 614 µm | **0.0%** | −1.438..−1.191 | 0.015 | 0.146 |
| | | | | R | (2,1) | 0.500 | 1.00 | 553 µm | 561 µm | **0.0%** | +1.351..+1.438 | 0.019 | 0.164 |
| 4.336 | 0.80 | 0.2 | on | L | (2,1) | 0.500 | 1.00 | 553 µm | 559 µm | **0.0%** | −1.438..−1.288 | 0.017 | 0.147 |
| | | | | R | (2,1) | 0.500 | 1.00 | 554 µm | 561 µm | **0.0%** | +1.204..+1.438 | 0.027 | 0.178 |
| 4.400 | 0.81 | 0.2 | on | L | chaos | 0.512 | 0.88 | 559 µm | 951 µm | **0.0%** | −1.438..−1.201 | 0.057 | 0.241 |
| | | | | R | chaos | 0.502 | 0.99 | 559 µm | 627 µm | **0.0%** | +1.271..+1.438 | 0.057 | 0.317 |
| 4.661 | 0.86 | 0.2 | on | L | chaos | 0.406 | 0.06 | 997 µm | 2094 µm | 21.5% | −1.443..−0.687 | 0.549 | 0.306 |
| | | | | R | chaos | 0.428 | 0.05 | 952 µm | 1791 µm | 8.2% | +0.871..+1.438 | 0.359 | 0.252 |
| 4.986 | 0.92 | 0.2 | on | L | chaos | 0.393 | 0.13 | 1175 µm | 2385 µm | 86.2% | −1.438..−0.329 | 0.513 | 0.537 |
| | | | | R | chaos | 0.389 | 0.09 | 1173 µm | 2342 µm | 77.5% | +0.593..+1.438 | 0.351 | 0.434 |
| *drag off* | | | | | | | | | | | | | |
| 4.300 | 0.79 | 0.2 | off | L | chaos | 0.579 | 0.24 | 593 µm | 1727 µm | 78.6% | −1.438..+0.445 | 1.360 | 0.502 |
| | | | | R | chaos | 0.551 | 0.14 | 711 µm | 1838 µm | 63.2% | +0.621..+1.539 | 0.918 | 0.522 |
| 4.661 | 0.86 | 0.2 | off | L | chaos | 0.404 | 0.05 | 1000 µm | 2100 µm | 68.2% | −1.438..+0.833 | 2.236 | 0.863 |
| | | | | R | chaos | 0.413 | 0.08 | 983 µm | 2199 µm | 63.8% | +0.375..+1.438 | 0.887 | 0.656 |
| *no damping* | | | | | | | | | | | | | |
| 4.336 | 0.80 | 0 | on | L | chaos | 0.364 | 0.13 | 1237 µm | 6667 µm | 0.0% | −1.438..−0.917 | 0.251 | 0.317 |
| | | | | R | chaos | 0.354 | 0.12 | 1245 µm | 5506 µm | 0.0% | +1.048..+1.438 | 0.247 | 0.313 |

\* All intervals lie in 1.89–2.11 drive periods (a slight 1.9/2.1 alternation)
and f2 = 1.00. The classifier's max-error closure test (tol 0.24 periods over the
whole post-transient record) rejects it, but it is effectively (2,1).

In the trapped runs the droplets sit as stationary bouncers at x = ±1.398, about
0.04 cm in from the release point. The oscillation in the second half is
0.02–0.06 cm.

## 4. Verdict

1. **Damping fixes the vertical dynamics, but only below 0.8 Γ_F.** A modest
   dashpot (ζ ≈ 0.15–0.2, e_dry ≈ 0.6) with t_c = 4.5 ms gives a clean (2,1)
   walker-type bounce with ~0.55 mm flights for 0.55–0.79 Γ_F. Above about
   0.81 Γ_F every setting tried becomes chaotic, with 1–2 mm flights and
   0.39–0.43 impacts per period. The band that matters for walkers
   (0.8–0.92 Γ_F) is not reached with any (t_c, ζ) in the scan.
2. **Trapping holds exactly where the bounce is (2,1), or nearly so**:
   0.79, 0.80 and 0.81 Γ_F give 0% time outside for both droplets. These are
   *non-walking bouncers*, not confined walkers. At 0.86 Γ_F the droplets leave
   8–22% of the time, and at 0.92 Γ_F 78–86%. That is better than the undamped,
   drag-free silicone runs (35–93%), but it is not trapping.
3. **The contact drag is the dominant confining term.** At 0.79 Γ_F, switching
   it off turns the clean (2,1) trapped pair into chaos with 63–79% of time
   outside. At 0.86 Γ_F, outside goes from 8–22% (drag on) to 64–68% (drag off).
   Without the drag, the horizontal motion feeds back and destroys the (2,1)
   mode in the two-droplet runs. Drag alone (ζ = 0) at 0.80 Γ_F keeps both
   droplets inside (0%) despite chaotic, mm-to-6.7-mm flights. The "real"-mode
   self-drag is therefore *not* a substitute for the Moláček–Bush term. The
   docstring's double-counting worry does not hold up in practice.

## 5. Caveats and suspicious points

* The mode-table runs are 4 s (160 Faraday periods), and the wave memory near
  Γ_F is longer. The 10 s two-droplet runs agree with the 4 s single-droplet
  labels at 0.79–0.81 and at 0.86/0.92, though.
* "Apex" is max(y − R) per flight, measured from the undisturbed level z = 0. It
  can be negative for tiny hops (−46 µm at t_c = 6 ms, ζ = 0.2, Γ = 2.5).
  "Clearance" (y − R − η_read) is the better height measure.
* The classifier labels a 1.9/2.1 alternation as (2,1) when it passes the
  tolerance, and as "chaos" when one early interval does not (see §3 \*). f2 is
  the more robust indicator.
* The (2,1) band edge at Γ ≈ 4.3–4.4 is the same for t_c = 3, 4.5 and 6 ms and
  for ζ = 0.15–0.25. That points to something set by the wave field, not by the
  contact law. One possibility is the onset of the droplet's self-excited
  standing wave (memory), which in experiments gives walking instead of chaos.
  This was not tested here.
* Only one asymmetric seed per case. Escape fractions at 0.86 Γ_F (8% vs 22%
  between the two droplets) show substantial run-to-run scatter should be
  expected.

## 6. Raw single-droplet table (`--modes-report`)

apex/clr are per-flight medians and maxima after the transient. "mode(F>0)" is
the classifier applied to F_N > 0 onsets instead of δ > 0. "x ptp" is the
horizontal excursion over the run.

```
  tc drag  zeta  gamma  G/GF     mode imp/per  apex med  apex max  clr med  clr max    f2 mode(F>0)  x ptp
 3.0    0  0.10   2.50  0.46    (2,1)   0.500     577um     595um    711um    728um  1.00     (2,1)  0.453
 3.0    0  0.10   3.00  0.55    (2,1)   0.500     583um     685um    720um    826um  1.00     (2,1)  0.084
 3.0    0  0.10   3.50  0.65    chaos   0.645     462um    1008um    580um   1062um  0.33     chaos  0.406
 3.0    0  0.10   4.00  0.74    chaos   0.482     812um    2526um    913um   2599um  0.11     chaos  0.906
 3.0    0  0.10   4.30  0.79    chaos   0.493     739um    2340um    889um   2368um  0.12     chaos  1.405
 3.0    0  0.10   4.60  0.85    chaos   0.401    1233um    3021um   1289um   3087um  0.11     chaos  2.574
 3.0    0  0.10   4.90  0.90    chaos   0.329    1580um    5174um   1629um   5246um  0.04     chaos  2.494
 3.0    0  0.10   5.20  0.96    chaos   0.302    2387um    6097um   2462um   6176um  0.10     chaos  8.000
 3.0    1  0.00   2.00  0.37    chaos   0.624     402um     780um    508um    900um  0.38     chaos  0.053
 3.0    1  0.00   2.50  0.46    chaos   0.642     385um    1029um    505um   1078um  0.29     chaos  0.049
 3.0    1  0.00   3.00  0.55    chaos   0.550     481um    2170um    593um   2216um  0.25     chaos  0.376
 3.0    1  0.00   3.50  0.65    chaos   0.395    1069um    3196um   1165um   3251um  0.10     chaos  0.346
 3.0    1  0.00   4.00  0.74    chaos   0.409    1137um    3362um   1198um   3451um  0.10     chaos  0.278
 3.0    1  0.00   4.30  0.79    chaos   0.409     966um    3637um   1065um   3719um  0.09     chaos  0.104
 3.0    1  0.00   4.60  0.85    chaos   0.349    1635um    4965um   1620um   5084um  0.12     chaos  0.583
 3.0    1  0.00   4.90  0.90    chaos   0.291    2001um   13328um   2003um  13394um  0.06     chaos  1.353
 3.0    1  0.00   5.10  0.94    chaos   0.301    1859um   10030um   1857um  10047um  0.09     chaos  1.621
 3.0    1  0.00   5.30  0.98    chaos   0.224    3142um   16440um   3219um  16513um  0.06     chaos  1.038
 3.0    1  0.05   2.50  0.46    chaos   0.529     561um     757um    689um    882um  0.82     chaos  0.049
 3.0    1  0.05   3.00  0.55    chaos   0.605     488um     955um    615um   1034um  0.39     chaos  0.056
 3.0    1  0.05   3.50  0.65    chaos   0.546     589um    1997um    726um   2039um  0.24     chaos  0.320
 3.0    1  0.05   4.00  0.74    chaos   0.475     777um    2547um    902um   2589um  0.14     chaos  0.338
 3.0    1  0.05   4.30  0.79    chaos   0.433     952um    2841um   1100um   2879um  0.10     chaos  0.375
 3.0    1  0.05   4.60  0.85    chaos   0.354    1402um    3215um   1413um   3267um  0.14     chaos  0.434
 3.0    1  0.05   4.90  0.90    chaos   0.340    1613um    4818um   1565um   4886um  0.13     chaos  1.437
 3.0    1  0.05   5.20  0.96    chaos   0.237    2774um   13138um   2858um  13195um  0.08     chaos  0.950
 3.0    1  0.10   2.00  0.37    (3,2)   0.667      59um     385um    158um    478um  0.00     (3,2)  0.063
 3.0    1  0.10   2.50  0.46    (2,1)   0.500     574um     583um    711um    713um  1.00     (2,1)  0.050
 3.0    1  0.10   3.00  0.55    (2,1)   0.500     561um     678um    700um    823um  1.00     (2,1)  0.042
 3.0    1  0.10   3.50  0.65    chaos   0.658     438um    1047um    570um   1116um  0.40     chaos  0.050
 3.0    1  0.10   4.00  0.74    chaos   0.541     673um    2063um    826um   2084um  0.23     chaos  0.303
 3.0    1  0.10   4.30  0.79    chaos   0.471     842um    2241um    972um   2287um  0.14     chaos  0.477
 3.0    1  0.10   4.60  0.85    chaos   0.472     806um    2660um    961um   2703um  0.17     chaos  0.456
 3.0    1  0.10   4.90  0.90    chaos   0.396    1138um    3127um   1215um   3172um  0.08     chaos  0.558
 3.0    1  0.10   5.10  0.94    chaos   0.408    1126um    3566um   1197um   3594um  0.12     chaos  0.449
 3.0    1  0.10   5.30  0.98    chaos   0.368    1283um    5064um   1333um   5132um  0.16     chaos  1.013
 3.0    1  0.15   2.50  0.46    chaos   0.857     200um     446um    305um    547um  0.01     chaos  0.056
 3.0    1  0.15   3.00  0.55    chaos   0.687     352um     681um    465um    809um  0.40     chaos  0.082
 3.0    1  0.15   3.50  0.65    (2,1)   0.500     627um     637um    788um    798um  1.00     (2,1)  0.059
 3.0    1  0.15   4.00  0.74    (2,1)   0.500     645um     714um    826um    901um  1.00     (2,1)  0.066
 3.0    1  0.15   4.30  0.79    chaos   0.606     607um    1253um    766um   1283um  0.24     chaos  0.514
 3.0    1  0.15   4.60  0.85    chaos   0.432     950um    2876um   1057um   2937um  0.16     chaos  0.756
 3.0    1  0.15   4.90  0.90    chaos   0.476     837um    3078um    996um   3145um  0.19     chaos  0.709
 3.0    1  0.15   5.20  0.96    chaos   0.414    1057um    3349um   1170um   3423um  0.12     chaos  0.739
 3.0    1  0.20   2.00  0.37    (2,2)   0.999     202um     215um    303um    310um  0.00     (2,2)  0.044
 3.0    1  0.20   2.50  0.46    (5,5)   1.000     198um     349um    297um    456um  0.00     (5,5)  0.049
 3.0    1  0.20   3.00  0.55    chaos   0.865     254um     497um    366um    608um  0.05     chaos  0.050
 3.0    1  0.20   3.50  0.65    chaos   0.658     460um     687um    573um    819um  0.43     chaos  0.061
 3.0    1  0.20   4.00  0.74    chaos   0.581     634um     812um    818um    945um  0.71     chaos  0.357
 3.0    1  0.20   4.30  0.79    chaos   0.571     648um    1242um    856um   1270um  0.69     chaos  0.139
 3.0    1  0.20   4.60  0.85    chaos   0.556     636um    1341um    823um   1377um  0.31     chaos  0.826
 3.0    1  0.20   4.90  0.90    chaos   0.506     792um    2154um    934um   2194um  0.22     chaos  0.371
 3.0    1  0.20   5.10  0.94    chaos   0.406    1158um    2424um   1222um   2515um  0.07     chaos  0.744
 3.0    1  0.20   5.30  0.98    chaos   0.373    1505um    3418um   1577um   3496um  0.09     chaos  1.030
 3.0    1  0.30   2.00  0.37    (1,1)   1.000     126um     136um    217um    221um  0.00     (1,1)  0.046
 3.0    1  0.30   2.50  0.46    (2,2)   0.999     251um     264um    358um    364um  0.00     (2,2)  0.044
 3.0    1  0.30   3.00  0.55    (2,2)   1.002     137um     358um    201um    478um  0.00     (2,2)  0.047
 3.0    1  0.30   3.50  0.65    chaos   0.897     295um     516um    380um    638um  0.04     chaos  0.046
 3.0    1  0.30   4.00  0.74    chaos   0.745     408um     743um    558um    851um  0.31     chaos  0.063
 3.0    1  0.30   4.30  0.79    chaos   0.597     598um     972um    724um   1071um  0.38     chaos  0.775
 3.0    1  0.30   4.60  0.85    chaos   0.530     669um    1783um    835um   1859um  0.38     chaos  1.296
 3.0    1  0.30   4.90  0.90    chaos   0.485     849um    2019um    937um   2096um  0.14     chaos  1.174
 3.0    1  0.30   5.10  0.94    chaos   0.488     875um    2018um    975um   2106um  0.17     chaos  0.804
 3.0    1  0.30   5.30  0.98    chaos   0.623     558um    2075um    779um   2225um  0.24     chaos  0.432
 3.0    1  0.50   2.00  0.37    (1,1)   1.000      82um      90um    171um    173um  0.00     (1,1)  0.045
 3.0    1  0.50   2.50  0.46    (1,1)   1.000     147um     157um    237um    242um  0.00     (1,1)  0.045
 3.0    1  0.50   3.00  0.55    (1,1)   1.000     200um     226um    290um    322um  0.00     (1,1)  0.046
 3.0    1  0.50   3.50  0.65    (2,2)   0.999     335um     348um    457um    468um  0.00     (2,2)  0.058
 3.0    1  0.50   4.00  0.74    chaos   0.611     552um     742um    647um    835um  0.64     chaos  3.785
 3.0    1  0.50   4.30  0.79    chaos   0.587     630um     823um    720um    918um  0.67     chaos  3.844
 3.0    1  0.50   4.60  0.85    chaos   0.569     628um     904um    754um    998um  0.66     chaos  3.835
 3.0    1  0.50   4.90  0.90    chaos   0.632     599um     986um    693um   1083um  0.26     chaos  0.853
 3.0    1  0.50   5.10  0.94    chaos   0.626     620um    1035um    708um   1125um  0.23     chaos  0.951
 3.0    1  0.50   5.30  0.98    chaos   0.617     628um    1101um    767um   1204um  0.40     chaos  2.334
 3.0    1  0.70   2.00  0.37    (1,1)   1.000      38um      46um    126um    127um  0.00     (1,1)  0.045
 3.0    1  0.70   2.50  0.46    (1,1)   1.000     119um     126um    207um    210um  0.00     (1,1)  0.045
 3.0    1  0.70   3.00  0.55    (1,1)   1.000     180um     190um    269um    274um  0.00     (1,1)  0.044
 3.0    1  0.70   3.50  0.65    (1,1)   1.000     234um     247um    323um    334um  0.00     (1,1)  0.044
 3.0    1  0.70   4.00  0.74    (2,2)   1.000     282um     408um    368um    527um  0.00     (2,2)  0.037
 3.0    1  0.70   4.30  0.79    chaos   0.995     328um     500um    387um    618um  0.00     (6,6)  0.027
 3.0    1  0.70   4.60  0.85    chaos   0.907     362um     588um    476um    707um  0.10     chaos  0.074
 3.0    1  0.70   4.90  0.90    chaos   0.713     482um     831um    649um    914um  0.36     chaos  0.875
 3.0    1  0.70   5.10  0.94    chaos   0.593     647um     870um    761um    965um  0.59     chaos  1.894
 3.0    1  0.70   5.30  0.98    chaos   0.640     595um     939um    717um   1033um  0.40     chaos  1.282
 3.0    1  1.00   2.00  0.37    (1,1)   1.000      12um      19um     99um     99um  0.00     (1,1)  0.045
 3.0    1  1.00   2.50  0.46    (1,1)   1.000      85um      92um    173um    175um  0.00     (1,1)  0.044
 3.0    1  1.00   3.00  0.55    (1,1)   1.000     156um     163um    245um    247um  0.00     (1,1)  0.043
 3.0    1  1.00   3.50  0.65    (1,1)   1.000     218um     227um    306um    310um  0.00     (1,1)  0.044
 3.0    1  1.00   4.00  0.74    (1,1)   1.000     273um     288um    362um    372um  0.00     (1,1)  0.045
 3.0    1  1.00   4.30  0.79    (2,2)   1.000     308um     416um    399um    525um  0.00     (2,2)  0.028
 3.0    1  1.00   4.60  0.85    (4,4)   1.002     340um     517um    419um    628um  0.00     (4,4)  0.018
 3.0    1  1.00   4.90  0.90    chaos   0.869     403um     615um    512um    717um  0.13     chaos  0.085
 3.0    1  1.00   5.10  0.94    chaos   0.723     490um     706um    633um    811um  0.38     chaos  3.916
 3.0    1  1.00   5.30  0.98    chaos   0.599     633um     792um    751um    886um  0.65     chaos  4.343
 4.5    1  0.05   2.50  0.46    chaos   0.554     427um     647um    548um    780um  0.66     chaos  0.047
 4.5    1  0.05   3.00  0.55    chaos   0.535     506um     940um    632um    985um  0.37     chaos  0.050
 4.5    1  0.05   3.50  0.65    chaos   0.489     635um    1966um    757um   1993um  0.20     chaos  0.365
 4.5    1  0.05   4.00  0.74    chaos   0.414     949um    2630um   1040um   2664um  0.10     chaos  0.736
 4.5    1  0.05   4.30  0.79    chaos   0.385    1168um    2884um   1191um   2919um  0.15     chaos  0.461
 4.5    1  0.05   4.60  0.85    chaos   0.376    1129um    3200um   1156um   3280um  0.15     chaos  0.575
 4.5    1  0.05   4.90  0.90    chaos   0.390    1174um    5180um   1151um   5260um  0.10     chaos  0.613
 4.5    1  0.05   5.20  0.96    chaos   0.343    1479um    4779um   1497um   4861um  0.13     chaos  0.696
 4.5    1  0.10   2.50  0.46    (4,3)   0.751     266um     350um    389um    461um  0.33     (4,3)  0.054
 4.5    1  0.10   3.00  0.55    (4,2)   0.500     514um     599um    653um    740um  0.98     (4,2)  0.044
 4.5    1  0.10   3.50  0.65    chaos   0.586     508um     998um    635um   1033um  0.33     chaos  0.063
 4.5    1  0.10   4.00  0.74    chaos   0.559     523um    1849um    644um   1876um  0.19     chaos  0.310
 4.5    1  0.10   4.30  0.79    chaos   0.455     862um    2095um    991um   2134um  0.12     chaos  0.464
 4.5    1  0.10   4.60  0.85    chaos   0.353    1201um    3534um   1270um   3627um  0.13     chaos  0.729
 4.5    1  0.10   4.90  0.90    chaos   0.399    1090um    3026um   1162um   3054um  0.15     chaos  0.370
 4.5    1  0.10   5.20  0.96    chaos   0.293    1994um    6639um   2069um   6710um  0.11     chaos  0.912
 4.5    1  0.15   4.40  0.81    chaos   0.459     890um    1715um   1022um   1752um  0.05     chaos  0.499
 4.5    1  0.15   4.60  0.85    chaos   0.425    1027um    2837um   1109um   2908um  0.13     chaos  0.764
 4.5    1  0.20   2.50  0.46    (2,2)   0.998     274um     284um    393um    394um  0.00     (2,2)  0.049
 4.5    1  0.20   3.00  0.55    (2,1)   0.500     360um     379um    492um    499um  1.00     chaos  0.418
 4.5    1  0.20   3.50  0.65    (2,1)   0.500     508um     515um    674um    676um  1.00     (2,1)  0.070
 4.5    1  0.20   4.00  0.74    (2,1)   0.500     536um     544um    726um    728um  1.00     (2,1)  0.064
 4.5    1  0.20   4.30  0.79    (2,1)   0.500     546um     554um    759um    765um  1.00     (2,1)  0.071
 4.5    1  0.20   4.40  0.81    chaos   0.515     558um    1070um    767um   1099um  0.82     chaos  0.264
 4.5    1  0.20   4.50  0.83    chaos   0.562     563um    1055um    779um   1088um  0.34     chaos  0.278
 4.5    1  0.20   4.60  0.85    chaos   0.461     897um    1711um   1041um   1718um  0.05     chaos  0.285
 4.5    1  0.20   4.75  0.88    (3,1)   0.333    1034um    1102um   1137um   1145um  0.00     (3,1)  0.227
 4.5    1  0.20   4.90  0.90    chaos   0.390    1138um    2257um   1184um   2335um  0.05     chaos  0.730
 4.5    1  0.20   5.20  0.96    chaos   0.368    1360um    2653um   1407um   2704um  0.06     chaos  0.725
 4.5    1  0.25   4.40  0.81    chaos   0.518     553um     656um    753um    829um  0.92     chaos  0.528
 4.5    1  0.25   4.60  0.85    chaos   0.637     527um     959um    743um   1049um  0.46     chaos  0.472
 4.5    1  0.25   4.90  0.90    chaos   0.375    1013um    1572um   1112um   1615um  0.00     chaos  0.572
 4.5    1  0.30   2.50  0.46    (2,2)   1.001      27um     222um     92um    324um  0.00     (2,2)  0.047
 4.5    1  0.30   3.00  0.55    (2,2)   0.998     310um     320um    439um    440um  0.00     (2,2)  0.063
 4.5    1  0.30   3.50  0.65    chaos   0.604     450um     749um    565um    845um  0.47     chaos  1.259
 4.5    1  0.30   4.00  0.74    (2,1)   0.500     526um     581um    684um    729um  1.00     (2,1)  0.762
 4.5    1  0.30   4.30  0.79    chaos   0.604     530um     680um    702um    827um  0.64     chaos  0.698
 4.5    1  0.30   4.60  0.85    chaos   0.689     479um     899um    650um   1011um  0.34     chaos  0.562
 4.5    1  0.30   4.90  0.90    chaos   0.579     743um    1051um    849um   1112um  0.11     chaos  0.309
 4.5    1  0.30   5.20  0.96    chaos   0.372    1114um    1733um   1172um   1798um  0.13     chaos  0.730
 4.5    1  0.50   2.50  0.46    (1,1)   1.000     101um     109um    191um    194um  0.00     (1,1)  0.046
 4.5    1  0.50   3.00  0.55    (1,1)   1.000     150um     159um    239um    246um  0.00     (1,1)  0.046
 4.5    1  0.50   3.50  0.65    (2,2)   0.999     278um     288um    396um    405um  0.00     (2,2)  0.055
 4.5    1  0.50   4.00  0.74    chaos   0.990     240um     444um    339um    579um  0.01     (4,4)  0.051
 4.5    1  0.50   4.30  0.79    chaos   0.848     338um     566um    409um    681um  0.18     chaos  0.035
 4.5    1  0.50   4.60  0.85    chaos   0.906     342um     707um    462um    827um  0.08     chaos  0.032
 4.5    1  0.50   4.90  0.90    chaos   0.615     535um     848um    700um    941um  0.59     chaos  1.462
 4.5    1  0.50   5.20  0.96    chaos   0.697     473um    1080um    610um   1156um  0.36     chaos  0.881
 6.0    1  0.05   2.50  0.46    (4,2)   0.500     356um     473um    484um    604um  0.87     (4,2)  0.042
 6.0    1  0.05   3.00  0.55    (5,2)   0.400     756um     766um    818um    820um  0.00     (5,2)  0.051
 6.0    1  0.05   3.50  0.65    chaos   0.569     397um    1749um    516um   1780um  0.23     chaos  0.290
 6.0    1  0.05   4.00  0.74    (3,1)   0.333     808um     814um    911um    912um  0.00     (3,1)  0.224
 6.0    1  0.05   4.30  0.79    chaos   0.402     729um    2618um    852um   2659um  0.22     chaos  0.333
 6.0    1  0.05   4.60  0.85    chaos   0.395     998um    2756um   1044um   2792um  0.14     chaos  0.373
 6.0    1  0.05   4.90  0.90    chaos   0.387    1026um    2941um   1037um   2976um  0.12     chaos  0.640
 6.0    1  0.05   5.20  0.96    chaos   0.382     952um    5618um    969um   5722um  0.14     chaos  0.767
 6.0    1  0.10   2.50  0.46    (2,1)   0.500     262um     269um    384um    384um  1.00     (2,1)  0.053
 6.0    1  0.10   3.00  0.55    (2,1)   0.500     460um     475um    605um    614um  1.00     (2,1)  0.044
 6.0    1  0.10   3.50  0.65    chaos   0.632     333um     711um    468um    848um  0.35     chaos  0.048
 6.0    1  0.10   4.00  0.74    chaos   0.577     413um    1635um    545um   1649um  0.23     chaos  0.261
 6.0    1  0.10   4.30  0.79    chaos   0.427     848um    1929um    903um   1972um  0.17     chaos  0.503
 6.0    1  0.10   4.60  0.85    chaos   0.384    1030um    2776um   1090um   2837um  0.08     chaos  0.585
 6.0    1  0.10   4.90  0.90    chaos   0.416     846um    2593um    923um   2615um  0.13     chaos  0.823
 6.0    1  0.10   5.20  0.96    chaos   0.396    1129um    2932um   1120um   2983um  0.12     chaos  0.386
 6.0    1  0.20   2.50  0.46    (2,2)   1.002     -46um     213um      8um    322um  0.00     (2,2)  0.048
 6.0    1  0.20   3.00  0.55    (2,1)   0.500     300um     306um    432um    433um  1.00     (2,1)  0.067
 6.0    1  0.20   3.50  0.65    (2,1)   0.500     408um     414um    571um    573um  1.00     (2,1)  0.072
 6.0    1  0.20   4.00  0.74    (2,1)   0.500     433um     439um    620um    622um  1.00     (2,1)  0.054
 6.0    1  0.20   4.30  0.79    chaos   0.626     449um     461um    651um    661um  0.60     chaos  0.103
 6.0    1  0.20   4.60  0.85    chaos   0.422     900um    1776um    967um   1845um  0.12     chaos  0.728
 6.0    1  0.20   4.90  0.90    chaos   0.482     589um    1945um    685um   2021um  0.20     chaos  0.739
 6.0    1  0.20   5.20  0.96    chaos   0.432     846um    2129um    933um   2210um  0.17     chaos  0.729
 6.0    1  0.30   2.50  0.46    (1,1)   1.000      58um      92um    144um    180um  0.00     (1,1)  0.047
 6.0    1  0.30   3.00  0.55    (2,2)   1.002     -11um     241um     35um    356um  0.00     (2,2)  0.055
 6.0    1  0.30   3.50  0.65    (2,2)   0.998     314um     329um    459um    468um  0.00     (2,2)  0.229
 6.0    1  0.30   4.00  0.74    chaos   0.527     435um     468um    589um    621um  0.85     chaos  0.713
 6.0    1  0.30   4.30  0.79    chaos   0.883     243um     639um    356um    780um  0.10     chaos  0.061
 6.0    1  0.30   4.60  0.85    chaos   0.816     297um     759um    410um    885um  0.19     chaos  0.249
 6.0    1  0.30   4.90  0.90    chaos   0.489     695um    1211um    815um   1259um  0.15     chaos  0.390
 6.0    1  0.30   5.20  0.96    chaos   0.402    1015um    1646um   1070um   1722um  0.19     chaos  0.735
 6.0    1  0.50   2.50  0.46    (1,1)   1.000      53um      59um    142um    143um  0.00     (1,1)  0.046
 6.0    1  0.50   3.00  0.55    (1,1)   1.000      98um     104um    187um    188um  0.00     (1,1)  0.046
 6.0    1  0.50   3.50  0.65    (1,1)   1.000     142um     149um    231um    232um  0.00     (1,1)  0.047
 6.0    1  0.50   4.00  0.74    (2,2)   1.001     185um     329um    274um    458um  0.00     (2,2)  0.043
 6.0    1  0.50   4.30  0.79    chaos   0.903     243um     463um    343um    600um  0.10     chaos  0.032
 6.0    1  0.50   4.60  0.85    chaos   0.879     276um     581um    395um    718um  0.13     chaos  0.029
 6.0    1  0.50   4.90  0.90    chaos   0.840     292um     731um    411um    842um  0.14     chaos  0.070
 6.0    1  0.50   5.20  0.96    chaos   0.785     357um     849um    463um    954um  0.22     chaos  0.389
```
