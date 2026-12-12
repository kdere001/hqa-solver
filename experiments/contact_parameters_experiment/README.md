# Contact parameters: how stiff is a droplet on this bath?

**Verdict: the contact time comes from the droplet's static compliance, t_c ≈ 4.9 ms.
The usual estimate from the droplet's oscillation mode is 3–10 times too stiff.**

<p align="center">
  <img src="fig_regimes.png" width="90%">
</p>

## The question

The droplet pushes on the bath through a linear spring with a dashpot. The spring
is set by a contact time t_c, the dashpot by a damping ratio ζ. I had been tuning
both. Can they be fixed from the physics instead, and does the answer differ
between a 1D and a 2D bath?

## What I did

1. `contact1d.py` and [`DERIVATION.md`](DERIVATION.md): what the bath itself
   implies. The bath's own static stiffness under a Gaussian load, and its
   dynamic response, worked out in closed form and checked against the solver.
2. `phys.py`: three candidate laws for the droplet (the mode-2 oscillation of a
   cylinder or sphere, the same with a modal mass, and the static compliance of
   a point-loaded drop), run on a free and a pinned droplet, in 1D and in 2D.

## Findings

- The mode-2 law gives t_c ≈ 1.6–1.8 ms, 3–10× too stiff.
- The static compliance of a sphere gives t_c = 4.5–5.2 ms; I use 4.9 ms. This
  is where my hand-tuned value (4.5 ms) already was.
- With the stiff law, a free droplet on the 1D bath never walks. With the static
  compliance, the (2,1) bounce of real walkers appears in 2D (0.73–0.94 Γ_F) and
  on the 1D line load.
- ζ was not derived; I kept ζ = 0.2.

The full tables are in [`RESULTS.md`](RESULTS.md).

## Reproduce

```bash
python experiments/contact_parameters_experiment/contact1d.py --all   # bath stiffness, contact1d_*.png
python experiments/contact_parameters_experiment/phys.py --help       # the contact-law runs (jobs_*.txt list them)
python experiments/contact_parameters_experiment/summary.py flat
python experiments/contact_parameters_experiment/plots.py             # fig_regimes, fig_sensitivity
```

The pinned 2D runs use `modal_bath.py`, which needs `numba`.

## Files

| File | What it is |
|---|---|
| `contact1d.py`, `DERIVATION.md` | the bath's own stiffness, derivation and check |
| `phys.py` | runs with each contact law |
| `flatbath.py` | flat-bath driver for a free droplet (also used by the load-width experiment) |
| `modal_bath.py`, `sweep.py` | modal 1D/2D bath with a pinned droplet |
| `analyze.py`, `summary.py`, `plots.py` | classification of the bounce, tables and figures |
| `params.json`, `threshold.json`, `jobs_*.txt` | parameters, Faraday thresholds and the run lists |
