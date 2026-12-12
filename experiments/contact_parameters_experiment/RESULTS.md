# Parameter-free contact law: 1D vs 2D bath

- Figures: `fig_regimes`, `fig_sensitivity`.
- Data: `params.json`, `runs/`, `pinned/`.
- Rerun `python summary.py flat` and `python plots.py` to fold in late runs.

## Physical contact parameters
**Mode-2 law.** Frequencies from Rayleigh/Lamb: ω² = 6σ/(ρR³) for a cylinder and 8σ/(ρR³) for a sphere. Viscous decay: 4ν/R² for the cylinder (derived here) and 5ν/R² for the sphere (Lamb §355).

| Body | t_c | ζ |
|---|---|---|
| Cylinder | 1.80 ms | 0.375 |
| Sphere | 1.56 ms | 0.406 |

The weak-damping assumption gives about 10% error here (Oh = 0.23).

**Modal-mass variant.** The mode-2 effective mass is m/2 for a cylinder and 3m/10 for a sphere. This gives:
- cylinder: t_c = 2.55 ms, ζ = 0.26
- sphere: t_c = 2.85 ms, ζ = 0.22

**Static compliance under a point load.** Summing all modes for a load at the pole:
- Cylinder: K = 4πσ/(3R), so t_c = 3.82 ms.
- Sphere: the mode sum diverges logarithmically. Cutting it at l = 6–10 gives t_c = 4.5–5.2 ms; 4.90 ms was used.

The mode-2 law is 3–10× too stiff. The quasi-static drop compliance lands where the tuned value of 4.5 ms was.

## Regimes (s = R)

| Case | Contact law | Result |
|---|---|---|
| 2D axisymmetric, drop pinned | mode-2 | (1,1) up to 0.69 Γ_F, (2,2) 0.70–0.80, then chaos from 0.86. **No (2,1).** |
| 1D line, drop pinned, cylinder | mode-2 | (1,1) up to 0.87, (2,2) 0.88–0.94 |
| 1D line, drop pinned, F/W | mode-2 | **(2,1)₂ at 0.76–0.85** |
| A1: drop free, cylinder | mode-2 | Mostly (1,1). **Never walks.** |
| A2: drop free, F/W | mode-2 | Stationary (2,1) with drifting phase at 0.76–0.85, irregular from 0.88. **Never walks.** |
| 2D, drop pinned | modal mass | (2,1)₂ 0.75–0.95 |
| 1D cylinder | modal mass | no (2,1) |
| 1D F/W | modal mass | (2,1) at 0.52–0.57 and 0.85–0.87 |
| 2D | static compliance | **(2,1)₁ 0.73–0.94** |
| 1D cylinder | static compliance | no (2,1) |
| 1D F/W | static compliance | (2,1) 0.64–0.83 |

- Impact phase is about 2.9–3.5 rad in every case. It is locked in (1,1) and (2,1), and broad in the irregular states.

## Sensitivity (±30% in t_c and ζ)
The conclusions hold near the physical point:
- **2D:** no (2,1) at any of the 9 settings.
- **1D cylinder:** (1,1) or (2,2) everywhere.
- **F/W:** narrow, scattered (2,1) windows.

## Answer
With the mode-2 law and nothing tuned, the 2D bath does **not** reproduce the measured band, and no case walks.

The 2D-vs-1D contrast (2D has (2,1), the 1D cylinder has none) survives only for softer springs, for example the static-compliance law. Even then, the band starts at 0.73 rather than the measured 0.59.

## Not finished
- The free-drop variants: 5 of 48 runs done.
- The old-footprint check: 2 of 11 done.
- 3 refinement points.

## Final update (all runs finished: 121 free-drop runs, about 1,300 pinned)

**Free drop, old footprint (s = 1.34R).** Same verdict, with the transitions moved earlier:
- (1,1) up to 0.64 Γ_F
- (2,2) at 0.70
- (1,1) with drifting phase at 0.76–0.82
- irregular from 0.88

**Free drop, modal-mass law:**
- 1D cylinder: irregular; walks only at 0.99.
- 1D F/W: (2,1) at isolated points only (0.55, 0.85).

**Free drop, static-compliance law:**
- 1D cylinder: (1,1) up to 0.75, (2,2) at 0.80, irregular at 0.90, then a **(2,1) walker at 0.95–0.99, about 3.6 cm/s**.
- 1D F/W (W = 1.5λ): **stationary (2,1) at 0.65–0.85**, with no walking. This fits the analytic result that a 1.5λ channel load is 2.2× too weak to walk below about 0.86–0.95 Γ_F.

**Dashpot.** The damping for the static-compliance law was not derived; ζ was kept at its mode-2 value.
