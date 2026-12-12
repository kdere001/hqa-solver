# Reconciling the prescribed-bounce runs with Nachbin's papers

Script: `reconcile_nachbin.py`. Data: `reconcile_<case>.npz`, `reconcile_thresholds.json`,
`reconcile_impact.json`, `reconcile_fig1_map.npz` (cached conformal map of Nachbin's 2017 Fig. 1
cavity). Full census: `python reconcile_nachbin.py --report`.

The model, constants, integrator and census are the same as `prescribed_bounce.py` /
`RESULTS_prescribed.md`: R = 0.035, ρ = 0.949, σ = 20.6, ν = 0.16, c = 0.01, 80 Hz,
dt = T_F/800, 10 s runs, starting from a flat bath. "out" is the fraction of time a droplet spends
outside its own drawn cavity (side cavity 0.9 < |x| < 2.1 on its own side; |x| < 0.5 for Fig. 1).
"osc" is ptp(x) over the second half of the run. rms v is computed over all samples, contact
spikes included.

## Operator and threshold checks

- **Nachbin's chain as a matrix.** I assembled D = A2ᵀ(1/M)S A1ᵀE column by column. It matches
  `pool.dton(.., "nachbin")` to 5e-15. The matrix is 68% asymmetric, the symmetric part has 18
  negative eigenvalues, and max |Im λ| = 0.28. ‖D_n − D_g‖_F/‖D_g‖_F = 0.59.
- **Faraday thresholds, silicone.** Measured with the local k_F-demodulated method of
  `silicone_trapping.py`.

  | geometry | operator | Γ_F | paper |
  |---|---|---|---|
  | three-cavity pool, side cavity | nachbin | 5.106 | |
  | three-cavity pool, middle cavity | nachbin | **5.044** | two cavities: "Γ_F ≈ 5" (2017) |
  | three-cavity pool | galerkin (`silicone_thresholds.json`) | 5.420 (middle), 5.483 (side) | |
  | Fig. 1 cavity (L = 1, h = 0.5, 0.02 shelf, domain 4 cm, N = 128) | galerkin / nachbin | **6.030 / 6.036** | **≈ 6.1** (2017, Fig. 9) |

  On his own single cavity, our wave solver reproduces his threshold to 1%. On the three-cavity
  pool, his operator gives the "≈ 5" he quotes, and Galerkin gives 7% more.
- **What this does to the case list.** On the nachbin operator, Γ = 4.4 is 0.87 Γ_F. Γ = 5.2 is
  above threshold (1.03 Γ_F): in `n_single52` the bath grows to |η| ~ 2e6 (the run did not
  stop, but it is meaningless). The 0.86 Γ_F case uses 0.86 × 5.044 = 4.338.

## A1 — the same model on Nachbin's operator (three-cavity pool, contact phase as in the paper)

| case | Γ (Γ/Γ_F) | drop | out | exit | x range | osc | rms v (all / 2nd half) | peak v | ends at |
|---|---|---|---|---|---|---|---|---|---|
| n_single44 | 4.400 (0.87) | R | 96.4% | 0.36 s | +1.46..+2.33 | 0.006 | 0.44 / 0.006 | 4.1 | +2.29 (shelf) |
| n_single47 | 4.700 (0.93) | R | 96.6% | 0.34 s | +1.46..+2.46 | 0.005 | 0.47 / 0.004 | 4.8 | +2.46 (shelf) |
| n_single52 | 5.200 (1.03) | R | — | 0.35 s | bath supercritical, run invalid | | | | |
| n_two44 | 4.400 (0.87) | L | 95.9% | 0.41 s | −2.32..−1.44 | 0.010 | 0.46 / 0.010 | 4.5 | −2.28 (shelf) |
| | | R | 96.4% | 0.36 s | +1.46..+2.31 | 0.010 | 0.44 / 0.010 | 4.2 | +2.28 (shelf) |
| n_two086 | 4.338 (0.86) | L | 95.8% | 0.42 s | −2.32..−1.44 | 0.010 | 0.46 / 0.010 | 4.2 | −2.28 |
| | | R | 96.3% | 0.37 s | +1.46..+2.31 | 0.010 | 0.44 / 0.010 | 4.0 | +2.28 |

For comparison, the Galerkin runs (`RESULTS_prescribed.md`): single44 96.6% out, exit at 0.34 s;
two44 97.3% / 96.6% out.

The one difference: on the nachbin operator each droplet goes to its *own* outer shelf, so the
two do not merge.

**Verdict A1: the operator does not change trapping.** Both droplets escape within 0.34–0.42 s, at
4 cm/s.

The same holds on Nachbin's own Fig. 1 cavity, started at x = 0.45 as in his Fig. 9. He reports
a static centre bouncer at Γ = 4.95 and a limit cycle at 5.0. Ours:

| operator | Γ = 4.95 | Γ = 5.0 | Γ = 5.3 |
|---|---|---|---|
| nachbin | walks across the cavity, exits at 0.55 s, parks at −1.01 | same | same |
| galerkin | walks out of the near wall at 0.18 s, parks at +0.83 | same | parks at +1.01 |

## A2 — term-by-term audit

| term | Nachbin (2017 text; 2026 where it differs) | ours (`HQA.WaveSimulation`, `prescribed_bounce`) | match? |
|---|---|---|---|
| gravity | −g(t)η, g(t) = g(1 + Γ sin ω0t) | −g0(1 + γ sin Ωt)η, Ω = 2π·80 | yes |
| surface tension | +(σ/ρ)η_xx | +(σ/ρ)·second_derivative(η) (restoring sign) | yes (σ: 20.9 in 2017, 20.6 in 2026; we use 20.6) |
| (i) viscous φ | +2ν φ_xx | +2ν φ_xx, from the pre-kick φ | yes: present, + sign, factor 2 |
| (i) viscous η | η_t = DtN φ + 2ν η_xx | drift: η += dt(Dφ + 2ν η_xx) | yes: present, + sign, factor 2 |
| (iv) ν | 0.2 × 0.8 = 0.16 (2026); 0.16 (2017) | NU = 0.16, applied once | yes |
| (ii) pressure in φ_t | −(1/ρ)P_d with P_d = F/(πR²) (2017). 2026 writes P_d = F/(ρπR²) *and* −(1/ρ)P_d | −P/ρ once, P = F/(πR²) | yes for 2017; 2026 has an extra 1/ρ = ×1.054 (probably a typo) |
| (iii) footprint | indicator on \|x − X\| < R, F = ∫P_d dA (a 3D force on a 1D strip) | top-hat integrated exactly on cells, dx·ΣP = 2R·P0 | same continuum. His nodal support at dx = 0.03125 covers 2 or 3 nodes, i.e. a load of 0.89× or 1.34× the exact one, jumping as X moves |
| (iii) F(t) | 2017: (2π²mg/(ω0Tc)) sin(πτ/Tc), impulse = mgT_F. **2026 eq. (1): (2πmg/(ω0Tc)) sin(πt/Tc), impulse = mgT_F/π** | 2017 form, impulse checked to 2e-5 | yes for 2017; **the two papers differ by a factor π** |
| (vi) contact phase | τ = t mod T_F, contact for 0 ≤ τ < Tc with a sin drive, i.e. ω0t ∈ [0, π] mod 4π (centred on the peak of g) | identical | matches the text. **This is the term the results are most sensitive to (below)** |
| (vii) mass | m = (4/3)πR³ρ (3D) | M_DROP = (4/3)πR³ρ | yes. X'' = (F/m)(−η_x − cX') does not depend on m. m enters only through P_d ∝ m/(πR²) = (4/3)ρR |
| drag | c F X', c = 0.01 s/cm | the same, implicit in the closing half-kick | yes. Terminal speed −⟨η_x⟩/c, and no drag in flight |
| slope | η_x(X) pointwise | footprint mean (sinc 0.965) or `point` | ~yes |
| (v) DtN | φ_z = (1/M) DtN_w[φ](ξ(x)), symbol k tanh k, H_can = 1 | nachbin: A2ᵀ(1/M)S A1ᵀE exactly; galerkin: (dξ/dx)PᵀSP | nachbin = his chain; M = dx/dξ = \|J\|^½ in both |
| filters | none stated | none in HQA | yes |
| resolution | J = 128, oversampling 4 (2017); ~256 modes (2026); Verlet | N = 256 on L = 8, n_fine = 2048; Störmer–Verlet; dt = T_F/800 | consistent |
| mean of P | — | removed (a gauge) | no effect |

**(iii) Wave amplitude per impact** (`--checks`, `reconcile_impact.json`). Setup: droplet held at
x = 0 on a flat pool of depth H = 0.42.

| forcing | after one impact (Γ = 0) | after 40 impacts at 0.8 Γ_F,flat |
|---|---|---|
| 2017 F | end of contact: \|η\|max = 147 µm, \|η_x\|max = 0.20. One T_F later: 47 µm, slope 0.041 | 146 µm, slope 0.14 |
| 2026 F | 47 µm and slope 0.063, then 15 µm and slope 0.013 | 46 µm, slope 0.046 |

- With v = slope/c, a single 2017-form impact already gives a slope worth ~4 cm/s. That is the
  speed our droplets escape at (3.6–5.7 cm/s).
- His phase plots (2026 Figs. 6, 9–11, Γ = 4.1–4.4) show |Ẋ| ≤ 0.2–0.4 cm/s. That implies
  contact-averaged slopes of only ~0.002–0.004 at the droplet.
- His wave-profile figures (2017 Fig. 1a, 2026 Fig. 4) are drawn stacked without an amplitude
  scale, so an absolute amplitude cannot be read off them.

## Runs testing each mismatch

Single droplet, three-cavity pool, Γ = 4.4, paper's phase unless stated.

| case | change | out | exit | ends at | notes |
|---|---|---|---|---|---|
| g_single44_2pi | 2026 F (÷π) | 89.7% | 1.03 s | +2.45 | peak v 1.0 cm/s: slower, still escapes |
| n_single44_2pi | 2026 F, nachbin | 90.0% | 1.00 s | +2.46 | peak v 1.2 |
| g_single44_nodept | nodal support + point slope | 92.9% | 0.71 s | +2.11 | |
| n_single44_paper26 | nachbin + 2026 F + ρ² + nodal + point | **0.0%** | — | +1.460 | motionless (x 1.457..1.461 for 10 s) |
| n_single44_paper26cell | the same but cell footprint | 90.7% | 0.93 s | +2.42 | **so the hold above is grid pinning by the nodal support** |
| n_two44_paper26 | paper26, two droplets | L 88.2% / R 0% | L 1.18 s | −2.33 / +1.460 | R pinned (2-node start); L (on a node, 3-node load) escapes |
| f1n_495/500_paper26 | Fig. 1, paper26 | 0% | — | +0.453 | pinned at its start, no Hopf |
| f1n_500_p030 / p010 / p003 | Fig. 1, Γ = 5, P × 0.3 / 0.1 / 0.03 | 88% / 0 / 0 | 1.17 s / — / — | −0.83 / +0.367 / +0.368 | weak forcing: stops near the wall, never centres |

**Contact phase** (vi). The contact window is delayed by `phase` steps, out of 400 per drive
period; 100 steps = π/2 of the drive. Phase 100 is exactly what the paper's F(t) gives if the
drive is written g(1 + Γ cos ω0t).

Fig. 1 cavity, nachbin, Γ = 5.0, start at 0.45:

| phase | 0 | 50 | 65 | 75 | 85 | 100 | 150 | 200 | 300 |
|---|---|---|---|---|---|---|---|---|---|
| result | exits 0.55 s | swings ±0.81 over the shelf (75% out) | ±0.72 (54% out) | **inside, ptp 0.64, period 38 T_F** | **spirals into the centre** | static at the centre by 1 s | static at the centre | parks at 0.428 | exits 0.11 s |

- **Phase 100, Γ = 4.4–5.9:** always a static centre bouncer. No Hopf up to 0.98 Γ_F.
- **Phase 85, Γ scan (Fig. 1):**
  - 4.4 and 4.7: static at the centre.
  - 4.95: decaying spiral (ptp 0.054 at 3–4 s, 0.002 at 9–10 s).
  - 5.0: decaying spiral (0.089 to 0.013).
  - **5.3: limit cycle, ptp 0.37, period 29 T_F.**

  Nachbin finds static at 4.95 and a limit cycle at 5.0. So phase 85 has his Hopf bifurcation,
  between 5.0 and 5.3 instead of between 4.95 and 5.0.

Three-cavity pool, Γ = 4.4, nachbin unless stated:

| phase | single droplet (R) | two droplets |
|---|---|---|
| 0 (paper) | escapes 0.36 s | both escape |
| 65 | escapes 0.62 s | both escape, meet at x = 0 |
| 75 | trapped, ptp 0.61, period 46 T_F | trapped, ptp 0.55 / 0.58 |
| 80 | | trapped, ptp 0.45 / 0.45, rms v 0.9, period 39 T_F |
| **85** | **static at 1.322** | **trapped limit cycle, ptp 0.23 both, rms v 0.58, peak 1.33 cm/s, period 32.7 T_F, unchanged to 30 s** |
| 90 | | trapped, static |
| 100 | static at 1.391 (galerkin: 1.467) | static, both operators; also at 0.86 Γ_F |
| 85, galerkin | | static (L −1.390, R +1.468) |
| 85, 2026 F | | trapped, decaying spiral: ptp 0.09, then 0.002; \|v\| 0.15, then 0.013 |

`n_single47_ph85` (Γ = 4.7): limit cycle, ptp 0.34–0.44, period 36.5 T_F, trapped.

Compare Corrêa-Neto & Nachbin at Γ = 4.4:

- A solitary droplet spirals into a very mild oscillation, while the pair oscillates over a wider
  range. At phase 85 we have the same pattern: the solitary droplet is static and the pair
  oscillates.
- His positions are ±0.02–0.04 cm and speeds ±0.2–0.4 cm/s, with periods of 26 T_F (pair) and
  29 T_F (solitary). Ours: ptp 0.23 cm, speeds up to 1.3 cm/s, period 33 T_F.
- Our amplitude is therefore ~3–5× his, and our speed ~3× his.

## Conclusions

1. **The operator is not the cause.**
   - On the three-cavity pool, galerkin and nachbin escape identically at the paper's phase.
   - The nachbin operator does reproduce his "Γ_F ≈ 5" for this pool (5.044). Galerkin gives 5.42.
   - On his Fig. 1 cavity, both operators give his Γ_F ≈ 6.1 (6.03 / 6.04).
   - The operators do differ in detail: at phase 85, galerkin gives static droplets where nachbin
     gives a limit cycle.
2. **The equations as written match the text term by term.** The real discrepancies are:
   - The force amplitude differs by a factor π between the 2017 and 2026 papers. With the 2026
     form, speeds are ~4× lower but the droplets still escape.
   - The 2026 paper has an extra 1/ρ (5%).
   - His nodal footprint can pin the droplet to the grid. It "traps" a droplet, but motionless and
     depending on the grid, so it is not his reported dynamics.
3. **The contact phase is decisive.**
   - With contact at the paper's ω0t ∈ [0, π], nothing traps.
   - Delaying contact by 0.19–0.25 of a drive period (phase 75–100) trapped every droplet in every
     run made. Those runs used nachbin on both geometries, and galerkin on the three-cavity pool at
     phases 85 and 100.
   - Around phase 85, his qualitative picture appears: walls repel the droplet, a Hopf bifurcation
     at ~0.83–0.88 Γ_F on his single cavity, and a static solitary droplet versus an oscillating
     pair at Γ = 4.4 in the three-cavity pool.

**Unexplained.** The text fixes the contact phase at 0 (sin drive, τ = t mod T_F), and that phase
does not trap. Why his code behaves like a delayed phase is unknown: one possibility is a cos
drive, which is exactly phase 100. Even at the best phase, our amplitudes and speeds are ~3–5×
his, and his Γ = 5.0 limit cycle is a decaying spiral for us. Taking the 2026 F (÷π) at phase 85
gives his amplitudes, but only as a transient that decays. A single (phase, F) pair that gives
his limit cycles at his amplitudes was not found in this scan, which was coarse: one Γ per
phase, 10–30 s runs.
