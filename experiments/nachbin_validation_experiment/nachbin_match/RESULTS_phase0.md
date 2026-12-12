# Phase 0: numerical checks (PLAN_nachbin_match.md)

Driver: `nachbin_match.py`. Batch: `phase0.sh`. Logs: `logs/`.

## Edges (0a)

Setup: two drops, contact phase 85, 0.87 Γ_F of each operator, started at the cavity centres, 30 s. The table gives the late-half band amplitude of η at fixed probes, in cm.

| probe | x | mean η | Faraday band (35–45 Hz), nachbin | Faraday band (35–45 Hz), galerkin |
|---|---|---|---|---|
| side cavities | ±1.44 | −5e-3 to −8e-3 | 2.0e-2 | 2.8–3.4e-2 |
| middle | 0 | +8e-4 | 1.0e-2 | 1.3e-2 |
| shelf | ±2.5 | +8e-4 | 8.7e-4 | 1.0–1.4e-3 |
| shelf | 3.0 | +8e-4 | 1.3e-4 | 1.9e-4 |
| ends | ±3.9 | +8e-4 | **2e-6** | **3–4e-6** |

- **No Faraday waves reach the domain ends.** The amplitude there is about 1e-4 of the cavity value: the 0.02 shelf with ν = 0.16 absorbs them.
- **The flat ~8e-4 level is a static uniform level, not a wave.** It is the same in the middle cavity, on the shelf and at the ends. It is the volume displaced by the dimples under the drops.

## Absorbing layer (0b)

The layer is on for |x| > 3.0. It damps η and φ minus their domain means, with rate 100/s.

**Galerkin:** max|Δx| = 6e-4 cm over 30 s. Pass.

**Nachbin operator (limit cycle):**
- max|Δx| = 0.064 cm. It is acquired in the first 5 s and is constant afterwards.
- It is a phase shift of a neutrally phased limit cycle; the cycle itself is unchanged:

  | | ptp | period | mean x |
  |---|---|---|---|
  | without layer | 0.228 | 33.1 T_F | ±1.363 |
  | with layer | 0.229 | 33.0 T_F | ±1.363 |

**Γ_F with the layer:**
- galerkin: 5.4197 / 5.4825 (middle / side), against 5.4199 / 5.4825 without;
- nachbin: 5.0442 / 5.1061, against 5.0444 / 5.1061.

**Defect:** the layer as written does not conserve volume. The uniform level drifts by about −6e-3 over 30 s, which is harmless, since a uniform level is a gauge.

**Decision: no absorbing layer** in Phases 1–4.

## Resolution (0d), Nachbin's single cavity (Fig. 1 geometry)

| | N = 128 | N = 256 |
|---|---|---|
| Γ_F, nachbin operator | 6.036 | 6.034 |
| Γ_F, galerkin | 6.030 | **6.181** (+2.5%; his paper: ≈ 6.1) |
| nachbin, Γ = 5.3, phase 85, start 0.45: limit cycle ptp | 0.390 | 0.380 |
| period | 29.2 T_F | 28.7 T_F |
| mean x | −0.003 | +0.001 |

- **Nachbin operator:** converged at N = 128 in Γ_F and in limit-cycle statistics (3% in amplitude, 2% in period). Pointwise trajectories separate through the period difference (phase drift).
- **Galerkin:** not converged on this geometry at N = 128. Use N ≥ 256 (and check N = 512) for Galerkin on fig1.
- **Three-cavity pool:** the supplied matrices exist only at N = 256, so no resolution check there.

## Reproduction check

Three cavities, 0.87 Γ_F, phase 85, two drops, centre start:

| operator | result |
|---|---|
| nachbin | both trapped; synchronized mirror limit cycle; ptp 0.23 cm; period 33 T_F (matches `reconcile_n_two44_ph85_T30`) |
| galerkin | both static at −1.384 / +1.464 |
