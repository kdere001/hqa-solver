# Nachbin validation: can the solver reproduce the prescribed-bounce results?

**Verdict: yes, qualitatively, once the contact is delayed by about a fifth of a
drive period. His two-droplet state comes out right in kind but about 4× too large.**

<p align="center">
  <img src="nachbin_match/g2_dphi.png" width="80%">
</p>

## The question

Nachbin's 1D model prescribes the bounce: every droplet touches the bath for the
same half of each drive period. With it he reports droplets trapped in cavities,
and two droplets that synchronise. Before freeing the bounce, I wanted my solver
to reproduce his results with his model.

## What I did

1. `prescribed_bounce.py` ([`RESULTS_prescribed.md`](RESULTS_prescribed.md)):
   his model as written, on my Galerkin pool. Nothing traps; both droplets walk
   out of their cavities.
2. `reconcile_nachbin.py` ([`RESULTS_reconcile.md`](RESULTS_reconcile.md)):
   going through the differences one by one: his DtoN operator, his cavity, his
   force amplitude, his footprint, and the contact phase.
3. `nachbin_match.py` and `nachbin_match/` ([`PLAN.md`](PLAN.md), `RESULTS_*.md`):
   a planned match of his single-cavity and three-cavity results, and the initial
   phase differences of a pair.

## Findings

- The operator is not the cause. With his operator I get his Faraday threshold
  for this pool (5.04 against his "≈ 5"), and on his own cavity both operators
  give his 6.1 to 1%.
- The contact phase decides everything. Contact at the phase in his papers traps
  nothing. Delaying it by 0.19–0.25 of a drive period traps every droplet, and
  his picture appears: walls repel the droplet, a Hopf bifurcation near
  0.83–0.88 Γ_F, and a still single droplet against an oscillating pair.
- His pair comes out right in kind (the second droplet turns a still droplet into
  a mirror-synchronised oscillator) but the amplitude is about 4× his.
- Pairs lock in frequency, but the locked phase is not unique: it depends on the
  start, and a vertical offset of 0.16 ms moves it by about 150° (`g2_dphi.png`).
  This is why the free-bounce model and the phase sweep are needed.

## Reproduce

```bash
python experiments/nachbin_validation_experiment/prescribed_bounce.py --help
python experiments/nachbin_validation_experiment/reconcile_nachbin.py --report
zsh experiments/nachbin_validation_experiment/nachbin_match/g2.sh     # the phase-difference runs, 100 s each
python experiments/nachbin_validation_experiment/nachbin_match/g2_table.py
```

The other `nachbin_match/*.sh` scripts run the earlier phases; each `RESULTS_*.md`
names its script.

## Files

| File | What it is |
|---|---|
| `prescribed_bounce.py` | Nachbin's prescribed-bounce model on the Galerkin pool |
| `reconcile_nachbin.py` | the term-by-term comparison with his papers |
| `nachbin_match.py`, `nachbin_match/` | the planned match: run scripts, tables, results |
| `silicone_thresholds.json`, `reconcile_*.json` | Faraday thresholds and impact data |
