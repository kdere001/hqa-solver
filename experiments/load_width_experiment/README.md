# Load width: putting a 3D droplet on a 1D bath

**Verdict: spread the droplet's force over W_eq = 4/k\* ≈ 0.64 λ_F. Then a line
load on the 1D bath walks at the same threshold as a point force on a 2D bath.**

<p align="center">
  <img src="speeds.png" width="90%">
</p>

## The question

The bath is one-dimensional but the droplet is not. Its weight has to be turned
into a force per unit length, and the obvious choices (the droplet's diameter,
a channel width) give different walking thresholds. Which width makes the 1D
model behave like the real 2D bath?

## What I did

I solved for the exact steady walking state on a flat bath, in 1D and in 2D,
without simulating: each Fourier mode of the wave field is integrated over one
bounce in the droplet's own frame, and the walking speed comes from balancing
the wave force against drag. Near the walking threshold both kernels reduce to
a decaying standing wave, and the only difference is the geometric factor in
front. Matching the onset in 1D to the onset in 2D gives

    W_eq = 4 / k*  ≈ 0.64 λ_F

## Findings

- The theory matches direct simulations of the solver to 2–5% (`speeds.png`,
  `validate.py`), so the solver's walking is right.
- The odd walking thresholds of earlier free-bounce models came from how the
  load was spread, not from 1D physics or a bug.
- With the line load F/W_eq, the 1D bath walks at the 2D threshold. This is the
  load width used in every later experiment.

The full derivation and tables are in [`RESULTS.md`](RESULTS.md).

## Reproduce

Each script's docstring gives its usage. In order:

```bash
python experiments/load_width_experiment/kernel.py            # memory kernel, kernel.png
python experiments/load_width_experiment/scan.py A B C D      # threshold scans, 1D and 2D
python experiments/load_width_experiment/thresholds.py        # thresholds.png
python experiments/load_width_experiment/speeds.py CASE ...   # theory speeds (cases in the docstring)
python experiments/load_width_experiment/summary_plot.py      # speeds.png, profiles.png
```

`free_profiles.py` folds earlier flat-bath runs that are not stored here, so
`profiles.png` needs those runs to be regenerated with
`experiments/contact_parameters_experiment/flatbath.py`.

## Files

| File | What it is |
|---|---|
| `wtheory.py` | the exact steady-walking solver (1D and 2D) |
| `kernel.py`, `scan.py`, `thresholds.py`, `speeds.py` | the calculations behind each figure |
| `sim_prescribed.py`, `validate.py` | direct simulations to check the theory |
| `free_profiles.py`, `summary_plot.py` | figures |
| `thresholds.txt` | threshold table |
