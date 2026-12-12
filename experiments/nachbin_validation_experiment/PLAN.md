# Plan: reproduce Nachbin's published results, then relax the bounce constraint

**Goal.**
1. Reproduce the published cavity results in our solver, with Nachbin's prescribed (2,1) model.
2. Change one ingredient at a time toward the physical, free-bouncing model.
3. At each step, record whether the trapped, oscillating, synchronized state survives.

Being experimentally grounded is a separate question from matching his numbers:
- **Experiment:** cavity trapping and tunnelling are observed experimentally (Nachbin et al. 2017; Papatryfonos et al. 2022, cooperative tunnelling at 0.903 Γ_F).
- **Simulation only:** synchronization of two trapped drops is, as far as we know, a model result.

## Targets (published numbers)

| # | Source | Geometry | Γ | Result to reproduce |
|---|---|---|---|---|
| T1 | 2017 PRF, Fig. 9 | single cavity (L = 1, h = 0.5, 0.02 shelf), Γ_F ≈ 6.1 | 4.95 / 5.0 | static centre bouncer at 4.95; limit cycle at 5.0 (Hopf at ~0.82 Γ_F) |
| T2 | 2026 CAM, Figs. 2–6 | three cavities (side 0.5 deep, middle 2, barriers 0.04) | 4.4 | solitary: tiny double-loop cycle, ±0.02 cm, ≤0.2 cm/s, period 29 T_F, stable to 4000 T_F. Pair: larger cycle (±0.03 cm, ±0.4 cm/s), mirror-synchronized, period 26 T_F |
| T3 | 2026, Figs. 7–8 | three cavities | 4.8 | disordered; nearly synchronized late |
| T4 | 2026, Figs. 9–10 | single barrier, 0.8 wide, 0.07 deep | 4.1 | solitary: inner cycle. Pair: outer cycle (±0.1 cm, ±1 cm/s), excellent synchronization |
| T5 | 2026, Fig. 11 | three cavities | 4.4 | left drop 30% heavier: no synchronization |

T1 and T2 are used for calibration. T3–T5 are used only for validation, never for tuning.

## Phase 0: numerical hygiene (edges, viscosity, resolution)

**What we have measured.** Trapped pair run (`reconcile_n_two44_ph85_T30`): the cavity max|η| is 1.8e-2. On the shelf it falls to 2.9e-3 (2.1–2.6) and 9.7e-4 (2.6–3.0), then stays flat at 8e-4 out to the ends (|x| > 3.5).
- **Interpretation.** The ends are at about 4.5% of the cavity amplitude. Because the level is flat, it is probably a long-wave or mean-level component, not reflected Faraday waves.
- **Status.** Not yet verified.

**Checks:**
- **0a, what is at the ends.**
  - Band-pass η at |x| > 3 around the Faraday frequency (40 Hz), and separately at low frequency.
  - Pass: the Faraday-band amplitude at the ends is below 1% of the cavity amplitude.
- **0b, sponge test.**
  - Add an absorbing layer for |x| > 3.2 only: extra damping on η and φ, ramped smoothly, and never inside the cavities or barriers.
  - Rerun the reference cases and re-measure Γ_F.
  - Pass: x(t) changes by less than 0.01 cm over 30 s, and Γ_F changes by less than 0.5%.
  - If it fails, keep the sponge for all runs.
- **0c, viscosity.**
  - ν = 0.16 (Nachbin's 0.8 × 0.2) is used everywhere in both models (`damped_bounce.FL`, `prescribed_bounce.NU`). Keep it.
  - Viscosity alone does not stop wrap-around in a periodic domain; the shelf and the sponge do that.
- **0d, resolution and footprint.**
  - Rerun the reference case at N = 256 and N = 512.
  - Always integrate the footprint over cells. The nodal footprint pins drops to the grid (found in reconcile).
- **0e, units.** Report Γ/Γ_F for each operator and geometry:
  - nachbin operator: 5.04 (three cavities);
  - Galerkin: 5.42 (three cavities);
  - Fig. 1 cavity: 6.03.

## Phase 1: his model in our solver (prescribed bounce)

**Fixed at paper values:** R = 0.035, ρ = 0.949, σ = 20.6, ν = 0.16, c = 0.01 (≡ C = 0.25), T_c = T_F/4, load 2F/(πR), dt = T_F/800.

**Knobs allowed.** Only what the papers leave ambiguous:
1. Contact phase. The text gives ω0t ∈ [0, π]. A cos drive would be our phase 100, and reconcile found a delay of 75–100 is needed.
2. Force amplitude: the 2017 value, or the 2026 value (smaller by a factor π).
3. Slope read: footprint mean or pointwise.
4. Operator: nachbin chain or Galerkin.

**Runs:**
- **1a, T1 (Hopf), Fig. 1 cavity.**
  - Phase ∈ {75, 80, …, 100} × Γ ∈ {4.8, 4.85, …, 5.4} × both amplitudes, on both operators.
  - 30 s each.
  - Map static / spiral / limit cycle / exit. Record the onset, period and amplitude.
- **1b, T2, three cavities.**
  - Use the best (phase, amplitude) from 1a.
  - Solitary and pair at Γ/Γ_F = 0.87, run to at least 100 s (4000 T_F, as in the paper).
  - Measure: amplitude, speed, period, R_j(t), and the horizontal phase difference.
- **1c, validation.** Run T3, T4 (needs a new map for the single barrier) and T5 with the 1b settings and no retuning.

**Success:**
- the states are right (solitary small, pair larger and synchronized; T5 not synchronized);
- periods within about 20%;
- amplitudes within a factor of 2.

**If no allowed point works:** document the mismatch. Asking Nachbin about the phase convention is a decision for Kaan.

## Phase 2: physical forcing, still prescribed (one change at a time)

**2a.** Load 2F/(πR) → F/W_eq (5.8× weaker).
- The wave per impact goes as load × A(phase), so the trapping window should shift toward π/2.
- Rescan the phase at T2. No compensation.

**2b.** Keep the drag at C = 0.25 (Nachbin-equivalent) as the common choice. Treat 0.17 as a sensitivity check only.

**Output:** whether his states exist with a physical load, and at which contact phase.

## Phase 3: release the vertical constraint

**Free-model choices, fixed by physics:**
- t_c = 4.9 ms (static compliance);
- C as in 2b;
- ζ is the one informed choice: pick ζ ∈ {0.15, 0.2, 0.3, 0.4} for which the free bounce lands nearest the Phase 2 contact phase.

**Runs:**
- **3a, warm start.**
  - Initialise the free model from the converged Phase 2 state: η, φ, x and v_x of each drop.
  - Put each drop on a (2,1) vertical orbit whose next impact falls at the prescribed phase.
  - Release, and watch whether the state persists, drifts or collapses.
  - This separates "a state exists but is not reached from rest" from "no state exists".
- **3b, homotopy.**
  - Wave pressure and horizontal kick use F_mix = (1 − s)·F_presc + s·F_N. The vertical ODE always uses F_N.
  - Ramp s from 0 to 1 over about 100 T_F, then hold.
  - Record the s at which the state breaks, if any, and what breaks first (bounce mode, phase, trapping, synchronization).
- **3c, cold start.** Drops released from rest on a flat bath, as in an experiment.

**Known risk.** At absolute Γ ≈ 4.4–5, our free drop has bounced irregularly in every run so far (cold starts). 3a and 3b test whether that is intrinsic.

## Phase 4: what the vertical dynamics adds (once Phase 3 has a state)

- **Vertical phase.** Start the drops with a parity offset (T_F/2) or a sub-period offset δ, and map horizontal locking.
- **T5 redone self-consistently.** The heavier drop now has its own bounce: does synchronization return?
- **Vertical locking.** Do the drops' impact phases lock to each other, and in or out of parity?

## Order and stopping rules

0 → 1a → 1b → (1c) → 2a → 3a → 3b → 3c → 4.

**Stop and reassess if:**
- Phase 0 fails without a sponge;
- 1a finds no Hopf in the allowed knob space;
- 3a collapses for every ζ.
