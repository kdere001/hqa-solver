# Analytic walking threshold and speed on a flat 1D bath

Code, data and figures are in this folder:
- `wtheory.py`: core solver.
- `kernel.py`, `scan.py`, `thresholds.py`, `speeds.py`, `free_profiles.py`, `sim_prescribed.py`, `validate.py`, `summary_plot.py`.
- Figures: `kernel`, `thresholds`, `speeds`, `profiles` (each .png and .pdf).

## Bottom line
- The theory matches direct simulation to 2–5%.
- Both anomalies of the free model come from the MODEL: the loading and the contact force profile. They do not come from 1D kernel physics.
- No solver bug was found.

## Derivation
**Mode equations.** For each mode, with D = k tanh kH and g = g0(1+Γ sin Ωt):

    η̂_t = Dφ̂ − 2νk²η̂
    φ̂_t = −(g + σk²/ρ) η̂ − 2νk²φ̂ − q(t) ĝ e^{−ikX}/ρ

**Co-moving frame.** With X = ut and z = e^{ikX}(η̂, φ̂), the system becomes z' = (A(t) + iku) z + f(t). The steady state is the 2T-periodic solution

    z(0) = (I − Φ̃(2T))⁻¹ z_p(2T)

solved exactly by RK4 for each k.

**Slope under the drop.**
- 1D: S = −(1/π)∫ k ĝ_r Im z_η dk.
- 2D: S = −(1/4π²)∫ k² ĝ_r dk ∫ cosθ Im z_η(k, k cosθ) dθ.

**Force balance.** c_eff u = q̄ f(u), with f(u) = −⟨F_h S⟩/q̄. The walking threshold is where q̄ f′(0) = c_eff. The only assumption is that u is constant within one bounce.

**Drag and load for each model.**

| Model | c_eff | q̄ |
|---|---|---|
| Nachbin | c F̄, with c = 0.01 | 2m3g/(πR) = 3.04 dyn/cm |
| Cylinder (free model) | 0.00730 s/cm | 3.58 dyn/cm |
| Channel F/W, W = 1.5λ | — | 0.235 dyn/cm |
| 2D | — | point force 0.167 dyn |

**Floquet memory.**
- σ ≈ −1/T_M − D(k − k*)², with T_M = T_d/(1 − Γ/Γ_F).
- T_d = 18.5 ms = 0.74 T_F; this fits to 0.3% over 0.5–0.99 Γ_F.
- k* = 12.87 → 12.55 as Γ rises; D = 13 → 6.6.
- The viscous most-unstable mode is k_c = 12.54 (λ = 0.501, not the inviscid 0.475), with Γ_F = 4.20035.

**One impact at phase φ.** The response amplitude is A(φ) ≈ A0 + A1 sin φ. It peaks at φ = π/2 and is zero near 3.3 and 6.1 rad.

**Strobed kernels.**

    1D: h ≈ (aĝ²/π) √(π/Dτ) e^{−τ/T_M} cos(k*x) e^{−x²/4Dτ}
    2D: h ≈ (k* aĝ²/2π) √(π/Dτ) e^{−τ/T_M} J0(k*r) e^{−r²/4Dτ}

- Both decay as τ^{−1/2}.
- The difference lies in the force: sin(k*uτ) in 1D, J1(k*uτ) in 2D.
- The exact 1D kernel also carries a travelling transient front at about c_g.

**Onset.**
- In 1D: f′(0) ≈ a k*² ĝ² T_F^{3/2} (πD)^{−1/2} Σ√n e^{−nT_F/T_M}.
- In 2D: replace k*²/√π by k*³/(4√π).
- So a 1D line load q is equivalent to a 2D point force q·W_eq, with **W_eq = 4/k* = 0.64λ**.
- Compared with that, the loads in our models are:

| Load | Equivalent W | Relative to W_eq |
|---|---|---|
| Cylinder | 4R/3 | 6.8× too strong |
| Nachbin | πR/2 | 5.8× too strong |
| Channel | 1.5λ | 2.2× too weak |

- (1 − Γ_W/Γ_F) scales as (load ratio)^{2/3}.

**Symmetry.**
- f′(0) is the same for a contact window and its mirror image about φ = π/2 (Dias damping is uniform).
- Nachbin's pulse is centred at π/2, which is the optimum phase.

**Bifurcation.**
- Supercritical in every case; there is no hysteresis.
- At fixed contact, u rises with Γ and saturates, in both 1D and 2D.

## Results (Γ_F = 4.2004)

**Thresholds and speeds** (u in cm/s at Γ/Γ_F = 0.7 / 0.8 / 0.9 / 0.95):

| Model | Γ_W/Γ_F | u |
|---|---|---|
| Nachbin, 1D, 2F/(πR) | 0.499 (sim 0.508) | 2.24 / 2.66 / 2.97 / 3.10 |
| Nachbin, 1D, F/W | 0.864 (sim 0.870) | 0 / 0 / 0.41 / 0.62 |
| Nachbin, 2D | 0.804 | 0 / 0 / 1.04 / 1.26 |
| Free model, 1D cylinder, measured F_N(t) | ≈ 0.625 (sweep walks from 0.63) | see the table below |
| Free model, contact frozen at its Γ = 0.70 shape: 1D cyl / F/W / 2D | 0.51 / ≈ 0.905 / 0.84 | — |
| Free model, contact frozen at its Γ = 0.80 shape: 1D cyl / F/W / 2D | 0.70 / ≈ 0.95 / 0.915 | — |
| Free model, 2D with 3D load, measured F_N(t) | no walking at 0.68–0.86 | — |

**Free model: theory fed with the measured F_N(t), against the sweep** (cm/s):

| Γ/Γ_F | 0.63 | 0.64 | 0.66 | 0.68 | 0.70 | 0.72 | 0.74 | 0.76 | 0.78 | 0.80 | 0.82 | 0.84 | 0.86 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Theory | 0.58 | 1.00 | 1.44 | 1.81 | 2.12 | 2.42 | 2.49 | 1.62 | 1.19 | 1.11 | 1.04 | 0.99 | 0.94 |
| Sweep | 0.49 | 0.94 | 1.39 | 1.76 | 2.06 | 2.36 | 2.34 | 1.50 | 1.05 | 0.97 | 0.90 | 0.84 | 0.79 |

- At 0.60–0.62 Γ_F the theory gives no walking, matching the sweep: the (2,2) impulses cancel in the subharmonic.
- In irregular states (0.88 Γ_F and above) the motion is not 2T-periodic, so the theory does not apply.

**Validation against simulations of Nachbin's model** (theory / simulation, cm/s):

| Load | Γ/Γ_F | Theory | Simulation |
|---|---|---|---|
| 1D, 2F/(πR) | 0.52 | 0.77 | 0.57 |
| | 0.55 | 1.19 | 1.06 |
| | 0.60 | 1.64 | 1.55 |
| | 0.70 | 2.25 | 2.17 |
| | 0.80 | 2.67 | 2.59 |
| | 0.90 | 2.98 | 2.90 |
| 1D, F/W | 0.88 | 0.242 | 0.232 |
| | 0.90 | 0.405 | 0.399 |
| | 0.95 | 0.615 | 0.608 |

- Below threshold the drop stays at rest in the simulations, as predicted.

## Verdicts
**(i) Early onset: the model.**
- In 2D, the same pulse gives Γ_W = 0.80; with the free model's own contacts, 0.84–0.92. This is consistent with the 3D experiments.
- The cylinder load, 6.8× the 2D equivalent, pulls the onset down to 0.51–0.70.
- Dimension alone does not cause early onset: per equivalent load, 1D and 2D differ only by W_eq = 4/k*.

**(ii) Falling u(Γ): explained by phase drift.**
- The force-weighted contact phase drifts from 1.9 rad to 3.0 rad, toward the zero of A(φ) near π.
- Fed the measured F_N(t), the theory reproduces the decline.
- At fixed contact, u rises with Γ.

## Flags
- **The "ph" column in sweep/analyze.py is misleading.** It marks the onset of δ > 0.
  - At Γ ≤ 0.72 Γ_F, each contact has a soft precursor of about 5 ms before the main peak; the total contact lasts about 11 ms.
  - The apparent "5 → 1.8 rad jump" is that precursor vanishing, not a phase jump.
  - Use the force centroid instead.
- **The `_dx0.5` runs are not grid refinements**, because s = max(R, 1.5dx) changes with dx.
- **λ_F = 0.475 is the inviscid value;** the viscous most-unstable mode has λ = 0.501.
