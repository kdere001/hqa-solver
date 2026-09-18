# HQA Solver

Hydrodynamic quantum analog: 1D water-wave solver for walking-droplet /
pilot-wave dynamics, with conformal-mapped variable-depth pools.

Capstone project (Minerva CP193/CP194, 2026–2027) — Kaan Dere.

## Status
Working 1D solver. Current version: `HQA_v8.py`.

**Important dependency:** the solver currently requires pre-computed matrices
(`A1.txt`, `A2.txt`, `M.txt`, `xi.txt`, `xiN.txt`) to run. These encode the
conformal mapping / pool geometry and are committed to the repo as inputs.

Generating these matrices independently — via our own Schwarz–Christoffel
mapping implementation (`sc_stripmap.py`) — is in progress and not yet
confirmed feasible. Progress notes: `sc_stripmap_progress.md`.

## Files
| File | Purpose |
|------|---------|
| `HQA_v8.py` | Main solver (current version) |
| `HQA_runner_8.py` | Runs the solver |
| `HQA_runner_8_flat.py` | Runner for the flat-pool case |
| `HQA_Sanity_Checks.ipynb` | Validation / sanity checks |
| `sc_stripmap.py` | Schwarz–Christoffel strip-map work (in progress) |
| `SC_Mapping_Validation.ipynb` | Validating the SC mapping |
| `sc_stripmap_progress.md` | Running notes on the SC-mapping effort |
| `A1, A2, M, xi, xiN (.txt)` | Precomputed input matrices (required to run) |

## Running