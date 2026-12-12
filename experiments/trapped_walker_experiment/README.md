# Trapped walker: finding where a free droplet bounces, walks and stays trapped

**Verdict: at 0.94 Γ_F with ζ = 0.2 and C = 0.10, a freely bouncing droplet keeps
bouncing, walks, and stays in its cavity. 27 of 27 long runs from different
starts stay trapped.**

## The question

With the bounce free, the droplet has to find its own bounce. For the two-droplet
experiment I need a regime where a single droplet does three things at once: keeps
bouncing, walks, and stays trapped in its cavity. Where is it?

## What I did

1. `damped_bounce.py` ([`RESULTS_damped.md`](RESULTS_damped.md)): an earlier study
   that added the dashpot and the Moláček–Bush contact drag to the free droplet. It
   showed the drag is what keeps the droplet in its cavity, but with the old
   parameters nothing walked above 0.8 Γ_F.
2. `g3.py`, `g3a.sh` ([`RESULTS_g3a.txt`](RESULTS_g3a.txt)): with the load width
   and contact time from the other experiments, one droplet in the right cavity for
   40 s, scanning Γ/Γ_F (0.85–0.97), ζ (0.15–0.40) and C (0.05–0.25). 80 runs.
3. `g3b.sh` ([`RESULTS_g3b.txt`](RESULTS_g3b.txt)): the three best candidates for
   100 s, from nine starts each (three positions × three release heights).

## Findings

- Of the 80 scan runs, 19 escape, 30 sit still, 16 jitter in place, and 15 walk.
- 0.94 Γ_F, ζ = 0.2, C = 0.10 walks and stays trapped. In the long runs, 8 of its
  9 starts walk, and the ninth jitters in place.
- None of the 27 long runs escapes.

## Reproduce

```bash
zsh experiments/trapped_walker_experiment/g3a.sh      # the scan, 80 runs of 40 s, 6 in parallel
python experiments/trapped_walker_experiment/g3.py --table --T 40
zsh experiments/trapped_walker_experiment/g3b.sh      # the long runs
python experiments/trapped_walker_experiment/g3.py --table --T 100
```

## Files

| File | What it is |
|---|---|
| `cavity_walker.py` | a free droplet in a cavity: the model the experiments use |
| `damped_bounce.py` | the free droplet with dashpot and contact drag (also used by other experiments) |
| `g3.py`, `g3a.sh`, `g3b.sh` | the scan and the long runs |
| `silicone_thresholds.json` | Faraday thresholds of the pool |
