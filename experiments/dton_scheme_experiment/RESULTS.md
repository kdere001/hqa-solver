# Galerkin vs Nachbin DtoN: the full record

**The Nachbin chain is not a Hamiltonian discretisation and it shows: an
unforced, inviscid bath gains a factor 6.7e3 in energy in 2 s, at the growth
rate its eigenvalues predict, and it does not conserve volume. Galerkin
conserves energy to O(dt²) and volume to the stored-matrix floor. Adopt
Galerkin.**
**What it does not do is change one shaken droplet's statistics by more than
the time step does:** in E4 the gap between schemes exceeds each scheme's own
dt → dt/2 spread in 7 of 60 comparisons (median ratio 0.39), and never
consistently across starts.

See `README.md` for the short version. This file is the full record: every
number below is printed by the command quoted with it and stored in the `.npz`
named with it. All runs: mapped three-cavity pool, `N = 256`, `L = 8`,
`dt = 3.125e-5 s` unless stated, `mode = "real"`, one droplet `R = 0.05`.

## What differs between the runs, and what does not

Only the operator. Two things would otherwise differ silently and are pinned
in `common.py`:

* **The contact spring.** `k = μ(π/t_c)²` uses the reduced mass, and the added
  mass `m_a = ρ/⟨G, DG⟩` is read through the operator: **0.01584 g/cm
  (galerkin) against 0.01569 (nachbin), −0.97%**, at `x = 0`. `k = 5562.13` is
  computed once from the galerkin `m_a` and used for both schemes
  (`operator_audit.npz: m_a_galerkin, m_a_nachbin, k_shared`).
* **The integrator.** `common.step` is the two-droplet study's loop verbatim
  (kick½ → drift → update_forces → kick½ → manage_ghost).

## E0 — the operators as matrices

```bash
python experiments/dton_scheme_experiment/operator_audit.py      # ~1 min, writes operator_audit.npz
```

The galerkin matrix is the cached `pool._D_map`; the nachbin matrix is
assembled by applying the solver's own matrix-free `dton` to unit vectors (it
reproduces `dton` on a random vector to 2.7e-15).

| | galerkin | nachbin |
|---|---|---|
| asymmetry ‖D−Dᵀ‖_F/‖D‖_F | 4.2e-16 | **3.20e-1** |
| asymmetry max\|D−Dᵀ\|/max\|D\| | 7.0e-16 | **6.78e-1** |
| eig(D): complex eigenvalues | 0 | 8 (max \|Im\| 0.281) |
| eig(D): min Re | −2.8e-14 | −1.7e-14 |
| eig(D): max Re | 115.18 | 174.37 |
| eig(½(D+Dᵀ)): negative | **0** (min −3.8e-14) | **18** (min −20.69) |
| eig(½(D+Dᵀ)): max | 115.18 | 213.58 |
| column sums max\|1ᵀD\|/max\|D\| (volume) | 2.9e-8 | **0.815** |
| row sums max\|D1\|/max\|D\| (constants) | 2.9e-8 | 1.1e-7 |
| mirror max\|D−RDR\|/max\|D\| | 9.4e-6 | 2.3e-6 |
| linear bath, γ=ν=0: max growth \|Im ω\| | 9e-5 (round-off, see below) | **5.00 /s** |
| linear bath, γ=0, ν=0.2: max Re of generator | 3e-13 | −3.8e-9 |
| cost per `dton` call (single-threaded; load-dependent) | 13.0 µs | 306 µs |

### The 18 negative eigenvalues: settled

`variable_bottom.tex` reports 18/256 negative eigenvalues of the symmetric part
in its tables and says elsewhere that none of 400 random fields had negative
energy. Both are true and they are different statements: **the symmetric part
of the nachbin chain has exactly 18 negative eigenvalues (min −20.69)**, and
D itself has no eigenvalue with negative real part (min Re −1.7e-14). The
negative directions are latent: a generic field projects mostly onto the
positive spectrum, which reaches +213.6.

### Volume

`d/dt ∫η dx = Δx 1ᵀDφ`, so the column sums decide volume conservation alone.
Nachbin's reach 0.815 of max|D|; its row sums (which the tex reports, 1.1e-7)
are small, which is why the defect was not seen. The galerkin floor 2.9e-8 is
the stored data's: **A1 is a partition of unity only to 5.54e-8** (max
|column sum − 1|), and the galerkin column sums inherit it.

### The bath's growth rate

At γ = ν = 0 the linear bath is `η_t = Dφ`, `φ_t = −Kη` with
`K = g − (σ/ρ)∂ₓ²`, so `η_tt = −DKη` and `ω² = eig(DK)` (ρ = 1). A symmetric
PSD D makes DK similar to `K^½DK^½`: every ω real. Galerkin: every ω real; the
9e-5 /s printed is the numerical splitting of the double zero eigenvalue (the
mass mode), not a growing mode. **Nachbin: a complex pair with growth rate
σ = 5.00 /s, at Re ω = 1484 rad/s (236 Hz), |k| = 36 /cm, centred at
x ≈ 0.00**, i.e. in the middle cavity. A non-symmetric D can have complex ω
even where ½(D+Dᵀ) ⪰ 0, so this — not the count of negative eigenvalues — is
the quantity that predicts unforced energy growth. E1 tests it.

Adding the model's viscosity (`ν = 0.2`, the full 2N×2N generator with the
`2ν∂ₓ²` terms) removes it: damping `2νk² ≈ 520 /s` at `|k| = 36` swamps 5 /s.
The largest real part is then the zero (volume) mode for both schemes.
**So the nachbin instability is an inviscid phenomenon; in every viscous run
(E3, E4) neither scheme has a linearly growing bath mode.**

### The uniform 2.5% offset: it is the stored metric

`variable_bottom.tex` records an "unexplained uniform 2.4% offset" between the
two energy forms. Measured on box modes:

```
⟨φ, D_nachbin φ⟩ / ⟨φ, D_galerkin φ⟩ − 1,   n = 1..32:  mean +0.02528, range [+0.02408, +0.02695]
```

Mode-independent to ±0.15 percentage points. The chain divides by the stored
metric `M`, and over one canonical period

```
Δξ ΣM = 7.800000      (Δξ = span/(n−1) and Δξ = mean diff agree)     L = 8.000
L / (Δξ ΣM) − 1 = +0.02564
median (dx/dξ implied by A1) / M = 1.025641
```

So the stored `M` integrates to 7.8, not 8 — **the map that `A1` and `xi`
encode is 2.564% longer than the one `M` encodes**, uniformly. Galerkin never
uses `M`; nachbin inherits a uniform 2.56% scale error. **Rescaling `M` to
integrate to `L` (a local copy; `HQA.py` and the `.txt` files untouched)
removes the offset: mean −0.00035, range [−0.00152, +0.00127].** It changes
nothing else: the rescaled chain still has asymmetry 0.320, 18 negative
symmetric eigenvalues, column sums 0.815 and a bath growth rate of 4.94 /s.

(Which of 7.8 and 8.0 is the true pool length is a question about how the
matrices were generated, not answerable from the files. The solver runs at
`L = 8`, and on that grid `A1`, `xi` and the physical spacing are mutually
consistent; `M` is the outlier.)

### Accuracy, on flat skylines

The supplied matrices encode one geometry, so accuracy against an exact
answer is only available on a flat bottom, where `D_exact = |k|tanh(|k|h)`.
Mapping arrays for flat skylines at `h = 0.4234` and `h = 0.02` are generated
by `sc_stripmap` (periodic cubic splines, `n_fine = 2048`): the same
construction as the supplied files, **but not those files**.

| | Rayleigh-quotient error, modes n ≤ 12 (k ≤ k_F) | n ≤ 64 | ‖D−D_ex‖_F/‖D_ex‖_F |
|---|---|---|---|
| galerkin, h = 0.4234 | **2.1e-5** | 2.8e-2 | 0.314 |
| nachbin, h = 0.4234 | 2.4e-4 | 3.6e-2 | **0.085** |
| galerkin, h = 0.02 | **2.1e-5** | 2.8e-2 | 0.335 |
| nachbin, h = 0.02 | 1.3e-3 | 5.1e-2 | **0.104** |

Galerkin is 11–60× more accurate at the wavenumbers the droplet excites
(k ≤ k_F ≈ 9.2, n ≤ 12) and **less** accurate near Nyquist: its Frobenius
error is 3–4× nachbin's, dominated by n ≳ 80, where its per-mode error
reaches ~50% (`fig_operator` panel d). On a flat skyline both are symmetric
to round-off and conserve volume; the defects above are specific to the
non-trivial map.

### The mirror defect

The stored files carry a mirror asymmetry under the exact physical and
canonical reflections of **P = A1ᵀE 7.2e-6, A2 5.3e-6, M 2.6e-7** (and the
canonical grid's centre is off by 2.9e-6 in ξ) — the ~1e-6 the 8-significant-digit
text format allows. Galerkin builds D from P twice, nachbin once from each
of A1 and A2, which is consistent with galerkin's larger operator defect
(9.4e-6 vs 2.3e-6). It lives inside the cavities (`fig_operator` panel f).

## E1 — bath only, γ = ν = 0

```bash
python experiments/dton_scheme_experiment/energy_tests.py --bath    # writes energy_bath.npz
```

Gaussian `η₀ = 0.01 exp(−((x−1.4375)/0.15)²)` in the right cavity, `φ₀ = 0`,
no droplet, 2 s.

| scheme | dt | max\|ΔE\|/E₀ | ratio | `WaveSimulation.energy()` | max\|Δ∫η\|/∫\|η₀\| |
|---|---|---|---|---|---|
| galerkin | dt | 2.01e-5 | | 4.40e-4 | 4.3e-8 |
| galerkin | dt/2 | 5.06e-6 | **3.98** | 4.33e-4 | 4.3e-8 |
| galerkin | dt/4 | 1.26e-6 | **4.00** | 4.42e-4 | 4.3e-8 |
| nachbin | dt | **6.72e3** | | 6.72e3 | 1.7e-2 |
| nachbin | dt/2 | 6.69e3 | 1.00 | 6.69e3 | 1.7e-2 |
| nachbin | dt/4 | 6.69e3 | 1.00 | 6.69e3 | 1.7e-2 |

**Galerkin converges at exactly O(dt²) (ratios 3.98, 4.00). Nachbin does not
converge at all (ratios 1.00) — the energy gain belongs to the operator.** Its
energy excess grows as `e^{2σt}` with a fitted **σ = 5.13 /s against 5.00 /s
predicted from the eigenvalues in E0** (printed by `plot_dton_schemes.py
energy`; fit over t > 1.2 s, dt). The prediction made from the matrix alone
is met by the dynamics.

Volume: galerkin holds `∫η` to 4.3e-8 — the A1 partition-of-unity floor —
at every dt; nachbin loses 1.7%.

### A diagnostic defect found on the way (in `HQA.py`, not fixed here)

With the repo's `WaveSimulation.energy()` galerkin shows a **dt-independent**
4.4e-4 (column 5). The cause is the surface-tension term: `energy()` writes it
as `½σ∫η_x²` with `η_x` from `spectral_derivative`, which zeroes the Nyquist
mode, while the kick uses `second_derivative`, which keeps it at `−k_N²`. A
flat pool never excites `k_N` from smooth data (its operator is diagonal in
Fourier), so the two forms agree there; the mapped operator is not diagonal,
galerkin puts |η̂_N| ≈ 6e-4 into it, and `energy()` misses
`½σk_N²|η̂_N|²`. Writing the term as `−½σ η·η_xx` (`common.wave_energy`)
gives the quantity the scheme conserves, and that is what the convergent
column measures. Both are stored (`E`, `E_repo`). This matters for any future
mapped-pool energy check: **with the repo functional, galerkin would appear
to fail the 1e-4 gate it in fact passes.** The fix belongs in `HQA.py`.

## E2 — one droplet, γ = ν = 0, no drag

```bash
python experiments/dton_scheme_experiment/energy_tests.py --drop    # writes energy_drop.npz
```

Released from `h₀ = 0.05 cm` at the right-cavity floor `x = +1.4375`, 2 s.
Energy normalised by the release energy `mgh₀ = 0.3660 erg/cm` (the energy
actually exchanged); `/E₀` is the two-droplet study's convention.

| scheme | dt | max\|ΔE\|/mgh₀ | ratio | max\|ΔE\|/E₀ | max\|Δ∫η\| (cm²) | x drift (cm) | impacts |
|---|---|---|---|---|---|---|---|
| galerkin | dt | 1.64e-4 | | 8.2e-5 | 5.8e-11 | −0.563 | 127 |
| galerkin | dt/2 | 1.72e-5 | 9.5 | 8.6e-6 | 5.7e-11 | −0.561 | 125 |
| galerkin | dt/4 | 8.28e-6 | 2.1 | 4.1e-6 | 5.9e-11 | −0.598 | 122 |
| nachbin | dt | **2.24e4** | | 1.12e4 | 7.2e-5 | +3.371 | 189 |
| nachbin | dt/2 | 1.92e4 | 1.17 | 9.58e3 | 7.0e-5 | +5.858 | 153 |

Galerkin closes the budget with the droplet in: ≤ 1.6e-4 of the release
energy, falling with dt (not cleanly O(dt²) — each impact onset is a kink the
step resolves only to its own accuracy). Nachbin's energy grows by 2e4
release energies and the droplet is thrown 3–6 cm across the pool. Fluid
momentum (`P` in the npz) is recorded only descriptively: the bottom breaks
translation invariance and neither scheme conserves it (range 0.29–0.32
galerkin, 1.27–1.34 nachbin, g·cm/s per cm).

The galerkin droplet walks −0.56 cm in 2 s on an unshaken inviscid bath. That
is the same inviscid symmetry-breaking that the next section establishes; it
is driven by the cavity's own asymmetry here, since x = 1.4375 is not a mirror
point.

## The symmetric-state anomaly

```bash
python experiments/dton_scheme_experiment/energy_tests.py --mirror  # writes mirror.npz
```

A droplet released at rest at `x = 0`, the exact mirror point (γ = 0, ν = 0,
no drag unless stated), 1.5 s:

| case | operator mirror defect | \|x\|(0.5 s) | \|x\|(1.0 s) | \|x\|(1.5 s) | growth rate |
|---|---|---|---|---|---|
| galerkin as built | 9.4e-6 | 9.9e-5 | 4.07e-2 | 1.20 | 10.8 /s |
| galerkin as built, dt/2 | 9.4e-6 | 9.7e-5 | 3.76e-2 | 1.18 | 10.6 /s |
| mirror-symmetrised, x₀ = 0 | 0 | **0** | **0** | **0** | — |
| mirror-symmetrised, x₀ = 1e-9 | 0 | 1.2e-7 | 4.76e-5 | 2.00e-2 | 11.8 /s |
| mirror-symmetrised, x₀ = 1e-6 | 0 | 1.2e-4 | 4.94e-2 | 1.24 | 10.7 /s |
| nachbin as built | 2.3e-6 | 1.8e-5 | 5.0e-5 | 2.5e-4 | 1.9 /s |
| mirror-symmetrised, x₀ = 1e-6, **ν = 0.2 + drag** | 0 | 6.9e-7 | 4.8e-7 | 3.7e-7 | **−0.68 /s** |

"Mirror-symmetrised" replaces the galerkin matrix by `½(D + RDR)` in a local
copy (`pool._D_map` monkeypatched inside the script). Growth rates are
least-squares fits of `log|x|` over `1e-8 < |x| < 1e-3`, `t > 0.3 s`.

**Verdict: (a), seeded by (b). Not a bug.**

* With an exactly mirror-symmetric operator the droplet stays at `x = 0`
  **exactly** (bitwise zero for 1.5 s). Nothing in the coupling, kernel,
  derivative or integrator breaks the symmetry; only the operator does. That
  rules out (c).
* Seeds of 1e-9 and 1e-6 grow at the same rate (11.8 and 10.7 /s) and their
  `|x|` stay in ratio 1000 through the linear phase: a linear instability of
  the symmetric state. dt/2 changes the as-built run by < 8% at 1 s and its
  rate by 2%: the instability is in the model, not the time step.
* The as-built galerkin run behaves like a ~1e-6 seed: the 9.4e-6 operator
  defect (from the stored files' 7e-6 mirror asymmetry, i.e. their 8 digits)
  is the seed, and the instability does the rest.
* **It is an inviscid instability.** With `ν = 0.2` and air drag the same
  1e-6 seed decays (−0.68 /s). On an inviscid bath the droplet's impact waves
  never decay, the memory is infinite, and the symmetric bouncer walks.
* Nachbin is not "more symmetric": its seed is comparable (2.3e-6) but its
  symmetric state grows at only 1.9 /s. The two schemes give different
  dynamics around the symmetric state, and only galerkin's is a Hamiltonian
  system's.

So: **at ν = 0 the centred case is not a valid control** (it is a Lyapunov
probe, as `walk_trajectories.py` already called the symmetric two-droplet run);
**at ν = 0.2 the symmetric state is stable at γ = 0**. The E4 starts are in
the side cavity, which has no mirror point, so none of them is a null control
in the first place.

## E3 — Faraday threshold of the right side cavity, per scheme

```bash
python experiments/dton_scheme_experiment/threshold.py               # ~5 min, writes threshold.npz
```

| | γ_F (k_F bisection) | γ_F (L2 linear fit) | slope |
|---|---|---|---|
| galerkin | **6.0394** | 6.0210 (8 pts) | 8.36 /s per unit γ |
| nachbin | **5.7755** | 5.7533 (9 pts) | 8.42 /s per unit γ |
| recorded (old chain) | 5.768 | | 8.54 |

**Nachbin's threshold is 4.4% below galerkin's** (−4.37% bisection, −4.45%
fit). The recorded 5.768 is reproduced by nachbin to 0.13%, confirming it came
from the chain. Every "0.80 γ_F" run made with the galerkin operator but the
recorded 5.768 was therefore at 0.764 of galerkin's own threshold, not 0.80.

`two_droplets.local_faraday_threshold` itself was tried first and **returned
its lower bracket 0.5 for both schemes**, because its growth measure is
positive there. The sweep shows why: both the cavity L2 norm and its k_F
demodulation are ~+2 /s for γ = 0…4, turn negative only near γ ≈ 4.5, and
cross zero again at threshold. Below γ ≈ 4 the 0.3 s window is measuring the
seeded packet propagating out and returning off the sills, not growth, so
bisection from 0.5 is not well posed. The threshold is the zero of the
supercritical branch (the documented method); the bisection here is bracketed
in [5, 8], where growth changes sign once. The two measures agree to 0.01 /s
above γ = 5.75.

## E4 — one shaken droplet, both schemes

```bash
python experiments/dton_scheme_experiment/threshold.py              # first: each scheme's gamma_F
python experiments/dton_scheme_experiment/dynamics.py --T 10         # ~15 min on 7 procs, writes dynamics.npz
python experiments/dton_scheme_experiment/plot_dton_schemes.py dynamics   # prints the census below
```

Right side cavity, **0.80 × own γ_F: γ = 4.8315 galerkin, 4.6204 nachbin**,
ν = 0.2, air drag, shared spring k, 10 s. Starts: `floor` (rest at
x = 1.4375 — not a mirror point, so a deterministic start, not a null
control), `offset` (rest at x = 1.4875), `kick` (floor, vx₀ = 0.1 cm/s). Each
at dt and dt/2: 12 runs.

**Every one of the 12 runs is classified `chaos`** by `mode_classifier`, at
0.23–0.39 impacts per drive period; the droplet is launched to median apexes
of 0.9–5.3 mm per window (max 17 mm) and leaves the drawn cavity walls for 0–92% of the
time. No run blew up. Paths decorrelate within seconds even between dt and
dt/2 of the SAME scheme (`fig_dynamics` panel a: galerkin `floor` drifts
+1.52 cm at dt and −0.15 cm at dt/2).

So the test is statistical: for each statistic, the inter-scheme gap
`|mean_G − mean_N|` against the larger intra-scheme spread
`max(|G_dt − G_dt/2|, |N_dt − N_dt/2|)`. 20 statistics × 3 starts:

```
E4 gap/spread: 7 of 60 entries > 1, 2 > 3, median 0.39, max 5.00
   5.00  start=offset  eta_max_6-10
   3.33  start=kick    eta_max_1-3
   1.74  start=kick    apex_median_1-3
   1.45  start=offset  apex_max_6-10
   1.16  start=offset  apex_max_1-3
   1.11  start=kick    imp_per_period_1-3
   1.08  start=offset  rms_vx
```

None of the seven recurs for the same statistic and window across starts,
and seven of sixty exceeding 1 is what scatter alone gives at this ensemble
size. **No scheme effect on the droplet's statistics is resolved above the dt
spread.** Pooled over the six runs per scheme (mean, [min, max]):

| statistic | galerkin | nachbin |
|---|---|---|
| net drift (cm) | −1.57 [−6.33, +1.52] | −0.50 [−5.98, +2.51] |
| rms vx (cm/s) | 1.00 [0.69, 1.42] | 0.84 [0.58, 1.33] |
| fraction of time outside cavity | 0.39 [0, 0.92] | 0.59 [0.10, 0.85] |
| impacts per period, whole run | 0.33 [0.27, 0.37] | 0.32 [0.23, 0.39] |
| median apex 1–3 s (cm) | 0.144 [0.104, 0.178] | 0.126 [0.095, 0.175] |
| median apex 6–10 s (cm) | 0.169 [0.132, 0.222] | 0.216 [0.112, 0.337] |
| max \|η\| 1–3 s (cm) | 0.0437 [0.0418, 0.0453] | 0.0402 [0.0355, 0.0438] |
| max \|η\| 3–6 s (cm) | 0.0432 [0.0381, 0.0457] | 0.0386 [0.0325, 0.0448] |
| max \|η\| 6–10 s (cm) | 0.0419 [0.0264, 0.0463] | 0.0353 [0.0278, 0.0445] |

The one consistent tendency is **max |η|: higher under galerkin in all three
windows** (P(galerkin run > nachbin run) = 0.89, 0.83, 0.75 over the 36 pairs),
by 9–19% in the means, with overlapping ranges. It is suggestive, not
established, and it has a confound that needs no operator physics at all:
galerkin is shaken 4.6% harder in absolute γ (4.83 vs 4.62), because that is
what "0.80 of its own threshold" means.

Volume: nachbin's `∫η` wanders by 6.4e-5 to 6.2e-4 cm² over these runs;
galerkin's by 2.1e-10 to 8.9e-10. With viscosity the nachbin bath has no
growing mode (E0), so its energy defect does not run away here; what remains
is the non-conservation of volume, the uniform 2.56% metric error, and the
4.4% shift of the threshold.

## What this does not establish

* **That galerkin is accurate**, beyond what is measured. On flat skylines it
  is 11–60× more accurate than nachbin for k ≤ k_F but 3–4× worse in
  Frobenius norm, dominated by the top third of the spectrum, where its
  per-mode error reaches ~50%. Those flat-skyline matrices come from
  `sc_stripmap`, not the supplied files, and the supplied geometry has no
  exact answer to compare with. Structure (symmetry, positivity, volume) is
  established; accuracy on the real pool is not.
* **Which pool length is right.** The stored `M` is consistent with a period
  of 7.8, the stored `A1`/`xi` and the solver with 8.0. The 2.5% offset is
  explained; who is wrong is a question about how the files were generated.
* **That the one-droplet dynamics is scheme-independent.** E4 has low power:
  the motion is chaotic, so the dt/2 spread is as large as the ensemble
  itself, and 10 s × 3 starts can only rule out an effect larger than that.
  A difference the size of the max-|η| tendency would need many more starts,
  ideally at a matched absolute γ as well as a matched γ/γ_F.
* **Anything about two droplets, walking, or the middle cavity.** One droplet,
  one cavity, one γ/γ_F. The inviscid symmetric-state instability is
  established at γ = 0 only; that viscosity stabilises it is shown for one
  seed, one 1.5 s run.
* **That nachbin's published scheme is wrong in general.** This is the chain
  as implemented here with these stored matrices. Its defects (asymmetry,
  indefinite symmetric part, column sums, the inviscid instability) are
  measured for this operator; whether a different pair of interpolants
  would share them is not tested.
* **Anything about earlier mapped-pool energy numbers made with
  `WaveSimulation.energy()`.** That functional misses the Nyquist part of
  the surface-tension energy (E1 above); it should be corrected in
  `HQA.py` before it is used as a gate on a mapped pool.
