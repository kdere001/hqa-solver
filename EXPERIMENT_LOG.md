# Experiment log

Every experiment I ran, in order, with its outcome. The ones with a folder are published in
`experiments/`; the rest were superseded by a later experiment or folded into one, and are kept
locally only.

## 1. The coupling and the solver

| # | Experiment | Outcome | Where |
|---|---|---|---|
| 1 | Ghost surface against adjoint (same-kernel) coupling | The ghost surface breaks energy and momentum conservation; the adjoint coupling keeps both. | `ghost_method_experiment/` |
| 2 | Capped power-law contact force against a linear spring | The capped law loses the droplet; the linear spring always catches it. | `force_law_experiment/` |
| 3 | First two-droplet runs on the variable bottom | The mapped solver gained energy, so the runs said nothing about the droplets. Led to 4. | not published |
| 4 | Discretising the mapped DtoN operator | The Galerkin (energy-based) operator is symmetric and conserves energy; the step-by-step one does not. | `dton_scheme_experiment/` |

## 2. Nachbin's prescribed-bounce model

| # | Experiment | Outcome | Where |
|---|---|---|---|
| 5 | His model as written, on my pool | Nothing traps; both droplets walk out. | `nachbin_validation_experiment/` (`RESULTS_prescribed.md`) |
| 6 | Free bounce with his silicone parameters, no damping, with a flat-pool control | The droplets leave their cavities 35–93% of the time. | not published |
| 7 | Going through the differences with his papers term by term | The contact phase decides trapping; the operator does not. | `nachbin_validation_experiment/` (`RESULTS_reconcile.md`) |
| 8 | Planned match of his single-cavity and three-cavity results, and phase differences of a pair | His picture comes out right in kind but about 4× too large; the locked phase of a pair depends on the start. | `nachbin_validation_experiment/nachbin_match/` |

## 3. The free bounce

| # | Experiment | Outcome | Where |
|---|---|---|---|
| 9 | Dashpot and Moláček–Bush contact drag on the free droplet | The drag keeps droplets in their cavities, but nothing walks above 0.8 Γ_F with those parameters. | `trapped_walker_experiment/` (`RESULTS_damped.md`) |
| 10 | Force spread over a channel of 1.5 λ_F; in-phase against out-of-phase pairs | Both droplets trap; replaced once the load width was derived (16). | `two_droplet_experiment/` (`channel_*`) |
| 11 | The bath's own stiffness under a droplet | Closed forms for the static and dynamic response, checked against the solver. | `contact_parameters_experiment/` (`contact1d.py`) |
| 12 | Flat-bath mode sweep of the free droplet (regime diagram) | Mapped which bounce modes appear at each Γ/Γ_F, and checked whether the irregular state is chaotic. | not published; driver `contact_parameters_experiment/flatbath.py` |
| 13 | Control: the same contact model on a 1D line and on a 2D bath, droplet pinned | The 2D bath keeps the (2,1) bounce up to 0.96–0.98 Γ_F; no 1D setting keeps it above about 0.88 Γ_F. | not published; code `contact_parameters_experiment/modal_bath.py`, `sweep.py` |
| 14 | Robustness of the flat-bath modes (grid, time step, domain, starts) | The mode does not change; the solver's built-in Faraday threshold is 5% high. | not published |
| 15 | Contact parameters from the physics | t_c ≈ 4.9 ms from the static compliance; the oscillation-mode estimate is 3–10× too stiff. | `contact_parameters_experiment/` |
| 16 | Exact walking threshold and speed on a flat bath, 1D and 2D | Load width W_eq = 4/k\* ≈ 0.64 λ_F; theory matches the solver to 2–5%. | `load_width_experiment/` |
| 17 | Search for a free (2,1) bounce at the walking regime | Dropped once I decided the (2,1) bounce is not required, only bouncing, walking and trapping. | not published |
| 18 | Exploratory scans of a single walker in a cavity with the older parameters | Superseded by 19. | not published |
| 19 | Scan for a trapped walker, then long runs from different starts | 0.94 Γ_F, ζ = 0.2, C = 0.10: bounces, walks, stays trapped; 27 of 27 long runs stay trapped. | `trapped_walker_experiment/` |
| 20 | Two droplets at that regime, 60 s, and the video | Both keep bouncing, walk and stay trapped. Ready for the phase sweep. | `two_droplet_experiment/` |
