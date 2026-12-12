# Two droplets

**Status: at the trapped-walker regime, two freely bouncing droplets, one in each
side cavity, keep bouncing, walk and stay trapped. The next step is the sweep over
their initial phase difference.**

<p align="center">
  <img src="../../docs/reference_run.gif" width="100%">
</p>

## The question

Two droplets that only talk through the shared wave field: do they lock in phase,
in anti-phase, drift, or slip? With a free bounce, one droplet can be pushing on
the bath while the other is in the air, which a prescribed bounce cannot show.

## What is here

- `run_cases.py`: the reference run (0.94 Γ_F, ζ = 0.2, C = 0.10, t_c = 4.9 ms),
  60 s, with the surface saved once per Faraday period.
- `anim_reference.py`: the video of that run, one frame per Faraday period, so it
  plays in real time. Left: the pool and the waterfall of the surface. Right top:
  horizontal phase space, with the horizontal velocity averaged over each Faraday
  period. Right bottom: vertical phase space of each droplet in the lab frame, not
  averaged, since each loop is one bounce; the last second faint, the latest bounce bold.
- `two_drop_animation.py`: recording and plotting helpers.
- `channel_lineload.py`, `channel_phase.py`: an earlier test with the force spread
  over a channel of 1.5 λ_F, before the load width was fixed. It asked whether
  in-phase and out-of-phase pairs behave differently (`channel_phase.png`).

## Reproduce

```bash
python experiments/two_droplet_experiment/run_cases.py long A    # 60 s of simulation, writes data/ref_A_T60.npz
python experiments/two_droplet_experiment/anim_reference.py      # out/anim/reference_run.mp4, needs ffmpeg
```
