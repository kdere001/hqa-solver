# Droplet–bath contact on a 1D free surface: what the bath itself implies

Companion to `contact1d.py` (numbers: `contact1d_results_N256.json`,
`contact1d_results_N512.json`). Units are CGS. Because the problem is 2D (x, z),
every droplet quantity is **per unit transverse length**: m [g/cm], F [dyn/cm],
stiffness [dyn/cm²], dashpot [g/(s·cm)].

## 0. Set-up

Linearised potential flow, finite depth h, gravity g, surface tension σ,
density ρ. A droplet at x_d pushes on the fluid with the pressure
P = F(t) G_s(x − x_d), and reads the surface through the same kernel:

$$
\eta_t = \mathcal D\phi,\qquad
\phi_t = -g\eta + \frac{\sigma}{\rho}\eta_{xx} - \frac{P}{\rho},\qquad
r(t) = \langle G_s,\eta\rangle,\qquad
G_s(x)=\frac{e^{-x^2/2s^2}}{\sqrt{2\pi}\,s}.
$$

In Fourier space, $\hat G_s(k)=e^{-s^2k^2/2}$ and $\mathcal D \to D(k)=|k|\tanh(|k|h)$:

$$
\hat\eta_{tt} + \omega^2(k)\,\hat\eta = -\frac{D(k)}{\rho}\,F(t)\,\hat G_s(k)\,e^{-ikx_d},
\qquad
\omega^2(k) = \Big(gk+\frac{\sigma k^3}{\rho}\Big)\tanh(kh).
$$

Let d = −r be the depression under the droplet (positive down). It is linear and
causal in F:

$$
d(t)=\int_0^\infty K(t')F(t-t')\,dt',\qquad
K(t)=\frac1\pi\int_0^\infty f(k)\,\frac{\sin\omega t}{\omega}\,dk,\qquad
f(k)=\frac{e^{-s^2k^2}D(k)}{\rho}.
$$

The bath compliance is (time dependence $e^{-i\Omega t}$)

$$
\chi(\Omega)=\int_0^\infty K(t)e^{i\Omega t}dt
=\frac1\pi\int_0^\infty\frac{f(k)\,dk}{\omega^2(k)-(\Omega+i0)^2},
$$

and the bath impedance is $Z(\Omega)=1/\chi(\Omega)$. It is useful to write it as

$$
Z(\Omega)=k_s - M(\Omega)\,\Omega^2 - i\,\Omega\,B(\Omega).
$$

This defines a frequency-dependent stiffness, mass and dashpot. The three items
asked for are its three limits or parts.

## 1a. Quasi-static response: the static stiffness k_s

At Ω = 0 the factor D cancels between f and ω²:

$$
\frac1{k_s}\equiv\chi(0)=\frac1\pi\int_0^\infty\frac{e^{-s^2k^2}}{\rho g+\sigma k^2}\,dk
=\frac{\ell_c}{2\sigma}\,e^{\beta^2}\operatorname{erfc}\beta,
\qquad \ell_c=\sqrt{\frac{\sigma}{\rho g}},\quad \beta=\frac{s}{\ell_c}.
$$

$$
\boxed{k_s=\frac{2\sigma/\ell_c}{e^{\beta^2}\operatorname{erfc}\beta}}
$$

* **Independent of the depth h, exactly.** In linear theory the static load is
  carried by gravity and surface tension alone. Deep and shallow water give the
  same k_s. Depth enters only the dynamics.
* $s\ll\ell_c$: $k_s\simeq\frac{2\sigma}{\ell_c}\big(1+\frac{2\beta}{\sqrt\pi}+\dots\big)$.
  This is the line-load value $2\sigma/\ell_c$ quoted in the brief, corrected for the
  footprint width.
* $s\gg\ell_c$: $k_s\simeq 2\sqrt\pi\,\rho g\,s$. This is hydrostatic: the
  displaced weight over an effective width $2\sqrt\pi s$.
* In a periodic box of length L, the k = 0 mode is frozen by volume
  conservation, so $1/k_s^{\rm box}=1/k_s-1/(\rho gL)$. With L = 8 this makes
  k_s 5% (silicone) to 9% (water) stiffer than the infinite-domain value.
* With the model's viscous terms (ν > 0), the steady state is not φ = 0. The
  symbol gains $4\nu^2k^4/D$, which adds +1.8% at ν = 0.16.

Silicone (ℓ_c = 0.1488 cm): k_s = 382 at s = 1.5 dx = 0.0469 (β = 0.315), and
354 at s = R = 0.035. Water-like (ℓ_c = 0.267): k_s = 640 at s = R = 0.05.

**3D comparison** (2D surface, same kernel):
$1/k_s^{3D}=\frac{1}{4\pi\sigma}e^{\beta^2}E_1(\beta^2)\simeq\frac{1}{4\pi\sigma}\big(2\ln\frac{\ell_c}{s}-\gamma_E\big)$.
This is the Moláček–Bush logarithm. In 1D the response is $e^{-|x|/\ell_c}$, so
the stiffness is finite and has no logarithm as s → 0.

## 1b. Dynamic response

**(i) High frequency: the added mass.** For Ω → ∞,
$\chi\to-\frac{1}{\Omega^2}\frac1\pi\int f\,dk=-\frac1{m_a\Omega^2}$, with

$$
\boxed{m_a=\frac{\rho}{\langle G_s,\mathcal D G_s\rangle}
=\frac{\pi\rho}{\int_0^\infty k\tanh(kh)\,e^{-s^2k^2}dk}}
\;\xrightarrow{h\gg s}\;2\pi\rho s^2,
\qquad \xrightarrow{h\ll s}\;\frac{4\sqrt\pi\,\rho s^3}{h}.
$$

This is exactly `PressureKernel.added_mass`. Equivalently, $K(t)\simeq t/m_a$ for
small t: an impulse J sets the read surface moving at $J/m_a$. A Gaussian of
width s behaves like a flat plate of half-width 2s, since the plate's 1D
free-surface added mass is $\frac\pi2\rho a^2$. Silicone: m_a = 0.0132 at s = 1.5 dx,
**3.6 m**. At s = R it is 0.0073, 2.0 m. Water-like: m_a = 0.0159, 2.1 m.

**(ii) Low frequency: the static stiffness.** Z(0) = k_s, from §1a.

**(iii) Radiation damping.** The pole of the integrand on the real k axis gives

$$
\operatorname{Im}\chi(\Omega)=\frac{f(k_\Omega)}{2\Omega\,c_g(k_\Omega)}
=\frac{e^{-s^2k_\Omega^2}\,D(k_\Omega)}{2\rho\,\Omega\,c_g(k_\Omega)},
\qquad \omega(k_\Omega)=\Omega,
$$

and the power radiated by a force $F_0\cos\Omega t$ is
$\bar P=\tfrac12\Omega\,\operatorname{Im}\chi\,F_0^2$. The equivalent dashpot is
$B(\Omega)=\operatorname{Im}\chi/(\Omega|\chi|^2)$.

* **Low-frequency limit, finite depth.** Here $\omega\to c_0k$ with $c_0=\sqrt{gh}$, so
  $\operatorname{Im}\chi\to\Omega/(2\rho g c_0)$ and
  $$\boxed{B(0)=\frac{k_s^2}{2\rho g\sqrt{gh}}}$$
  This limit is **finite**: a 1D surface radiates plane waves with no geometric
  spreading, so it behaves as a true dashpot down to zero frequency. As
  h → ∞, B(0) → 0, but it then rises to a plateau set by deep-water
  capillary–gravity waves.
* In 3D, $\operatorname{Im}\chi_{3D}=k_\Omega f(k_\Omega)/(4\Omega c_g)$ carries an
  extra factor $k_\Omega$, so B ∝ Ω → 0 at low frequency. Radiation damping during
  contact is therefore a much bigger effect in 1D than in 3D.

Exact values, computed by quadrature in `contact1d.impedance` (silicone,
s = 0.0469, h = 0.4234):

| Ω [rad/s] | 20 | 100 | 200 | 503 (drive) | 1000 | 2000 | 4000 |
|---|---|---|---|---|---|---|---|
| k_Ω [1/cm] | 1.0 | 5.9 | 11.0 | 22.0 | 35.4 | 56.6 | 90 |
| M(Ω) / m_a | 1.92 | 1.20 | 0.82 | 0.72 | 0.76 | 0.91 | 0.98 |
| B(Ω) [g/(s cm)] | 3.92 | 4.79 | 5.00 | 4.54 | 2.92 | 0.28 | 3e-5 |
| Re Z [dyn/cm²] | 372 | 223 | −53 | −2014 | −9666 | −4.8e4 | −2.1e5 |

B(0) = 3.85 from the formula. The quadrature gives 3.857 at Ω = 5. For water-like,
B ≈ 10.2 from 0 to 200 rad/s and 9.6 at the drive frequency. The dashpot cuts off
only once $k_\Omega s\gtrsim1$, i.e. Ω ≳ 1500 rad/s.

### The droplet on this bath

**Naive estimate (the brief's).** Droplet mass on the static spring:
$t_c=\pi\sqrt{m/k_s}$ = 9.7 ms (silicone), 10.7 ms (water). Adding the inertia gives
$\pi\sqrt{(m+m_a)/k_s}$ = 20.9 ms (silicone), 19.0 ms (water). Neither is right,
because B is not small. For the lumped oscillator (m + m_a, k_s, B), the damping
ratio is

$$
\zeta_{\rm bath}=\frac{B}{2\sqrt{k_s(m+m_a)}}\approx 0.76\text{–}0.89\ \text{(silicone)},\quad 1.2\text{–}1.3\ \text{(water)}.
$$

**The 1D bath has no ringing contact mode.** It is critically damped to
overdamped, and Re Z changes sign at Ω ≈ 190 rad/s (silicone): above that the
bath is mass plus dashpot. Because of the large B, the pole-finding route (solving
$1=m\Omega^2\chi(\Omega)$) gave only a spurious, strongly damped root, so it was dropped.

**Rigid droplet, no spring: the parameter-free bath-only contact.** The droplet's
bottom is constrained to the read surface. The contact force follows from the
acceleration constraint,
$F=\mu\big(g+\langle G_s,\mathcal D(-g\eta+\tfrac\sigma\rho\eta_{xx})\rangle\big)$
with $\mu=mm_a/(m+m_a)$, and the droplet releases when F < 0. The impact is
necessarily **plastic**: K(t) ≈ t/m_a, so the droplet and the fluid under it
must share momentum instantly. The droplet keeps $m/(m+m_a)$ of its speed
(0.22 silicone, 0.32 water) and loses the fraction $m_a/(m+m_a)$ of its energy
at once, into short waves. After that the motion is overdamped. Release
requires the surface to accelerate downward faster than g, and the overdamped
return never does that. Hence

$$
\boxed{e_{\rm bath\ only}=0,\qquad t_c\ \text{undefined (the droplet sticks)}}
$$

The lumped (k_s, m_a, B) model and the full solver agree on this. In the solver,
silicone never releases for V = 10–300 cm/s; the minimum F stays at ≥ 0.6 mg.
Water-like releases only after about 0.1 s, at e ≲ 0.004, once returning waves
arrive. With γ > 0 the droplet would be thrown off by the drive, like a
completely inelastic ball on a vibrating table.

**So in 1D the bath supplies inertia and dissipation, never the rebound.**
Any rebound must come from a compliance the solver does not resolve: the
droplet's own deformation. That is the only thing the contact spring k_c should
represent. If k_c is set from a 3D contact time, which in 3D lumps the drop
*and* the bath compliance, the bath is counted twice.

**Spring in series with the bath (HQA's model).** The droplet m and spring k_c
(+ c) push on Z(Ω). For a short contact ($\Omega_c^2\gg k_s/M$), the bath
stiffness drops out. The contact is a two-body collision against the slug
M ≈ m_a, drained by B:

$$
t_c^{\rm HQA}\simeq\pi\sqrt{\mu/k_c},\qquad
e\simeq\frac{m_a e_{\rm dry}(\zeta)-m}{m+m_a}\quad(\text{no radiation}),
$$

The rebound condition is $e_{\rm dry}>m/m_a$. Radiation lowers e further: a
three-element model with (k_s, M(Ω_c), B(Ω_c)) reproduces the solver to
Δe ≈ 0.01–0.07 and contact times to about 3% (§2). **Neither t_c nor e depends
on k_s** as long as t_c ≲ 6 ms. The static 1D stiffness, which was the original
worry, is irrelevant to the contact time. What matters is m_a/m and B.

**The parameter-free droplet compliance (UNSURE).** A 2D liquid cylinder has the
Rayleigh mode $\omega_n^2=n(n^2-1)\sigma/(\rho_dR^3)$. Its n = 2 half-period is
$\pi\sqrt{\rho_dR^3/6\sigma}$ = 1.8 ms (silicone), 1.7 ms (water). In 3D the same
mode-based estimate underpredicts the measured drop-on-solid contact time
($\approx2.6\sqrt{\rho R^3/\sigma}$, Richard–Clanet–Quéré) by about 2.3×. Taking
$t_{\rm drop}=C\sqrt{\rho_dR^3/\sigma}$ with C between 1.28 (mode) and about 2.6
(3D-calibrated), and $k_c=m(\pi/t_{\rm drop})^2$, the HQA contact time is
$t_c^{\rm HQA}=t_{\rm drop}\sqrt{m_a/(m+m_a)}$ ≈ **1.6–3.2 ms (silicone)**, i.e.
**ω t_c ≈ 0.8–1.6**. The 2D potential-flow decay rate of mode n is
$2n(n-1)\nu_d/R^2$, which gives $\zeta_{\rm drop}=4\nu_d/(R^2\omega_2)$ ≈ 0.37 for
silicone with ν_d = 0.2 St. How that maps onto the centre-of-mass dashpot is not
derived here.

**Moláček–Bush comparison.** $\sqrt{\rho R^3/\sigma}$ = 1.41 ms (silicone),
1.30 ms (water), so the 3 ms used is about 2.1 of these units and 4.5 ms is
about 3.2. In 3D, applying the same Gaussian-kernel bath algebra, with
$m_a^{3D}=8\sqrt\pi\rho s^3$ and the log k_s, gives $\pi\sqrt{m/k_s^{3D}}$ ≈ 4.0 ms at
s = R, close to the experimental 3–4 ms. In 1D the analogous number is 9.7 ms.
The static bath spring is about 2.4× softer in this sense in 1D. As shown above,
however, it does not set the contact time.

## 1c. What depends on dimension and what does not

Not dimension-dependent (holds for any surface dimension):
* The structure $d=\chi*F$, $Z=1/\chi=k_s-M\Omega^2-i\Omega B$.
* $m_a=\rho/\langle G,\mathcal DG\rangle$ and $1/k_s=\langle G,(\rho g-\sigma\nabla^2)^{-1}G\rangle$.
* The h-independence of k_s.
* $\operatorname{Im}\chi$ from the dispersion relation.
* The reduced-mass fast collision, $e=(m_ae_{\rm dry}-m)/(m+m_a)$.
* The plastic impulse for a rigid droplet, with loss fraction $m_a/(m+m_a)$.

Dimension-dependent:
* **k_s.** 1D: finite, $2\sigma/\ell_c$ for a point load, with exponential decay.
  3D: logarithmic in ℓ_c/s.
* **m_a scaling.** 1D: ρs². 3D: ρs³. The ratio m_a/m is O(1–4) in both with this
  kernel.
* **Radiation.** 1D: B finite as Ω → 0, $B(0)=k_s^2/(2\rho g\sqrt{gh})$, and the
  bath is critically damped. 3D: B ∝ Ω → 0, so the bath is lightly damped at
  contact frequencies.
* **The droplet's own spring.** For a 2D cylinder versus a 3D sphere, the
  prefactors differ (n = 2 mode $6\sigma/\rho R^3$ vs $8\sigma/\rho R^3$). The
  scaling $\sqrt{\rho R^3/\sigma}$ is the same.

## 2. Numerical check (flat pool, L = 8, h = 0.4234, γ = 0, ν = 0)

See `contact1d.py`. All solver numbers are from `HQA.WaveSimulation`, plus
`DropSystem` for the spring runs.

* **Static (slow ramp of F = mg, then hold).** The read deflection gives
  k_s = 403.08 (silicone) and 696.36 (water). The discrete periodic theory gives
  403.08 and 696.33, agreeing to 1e-5. The continuum values, 382 and 640, differ
  by exactly the box term $1/(\rho gL)$. With ν = 0.16: 410.15 measured vs
  410.14 theory.
* **Pulse (Gaussian force, J = mV).** The read response matches the modal theory
  to 2e-4 (relative L2). Laplace-transforming the record at Ω + 30i reproduces
  χ: against the discrete-box theory to ≤ 1e-4 at all Ω; against the continuum
  χ to ≤ 1e-4 for Ω ≤ 503 in silicone, and to about 1–2% at Ω ≥ 503 for water
  (box-mode spacing c_gΔk ≈ ε there). The added mass from the post-pulse read
  velocity, extrapolated back to the pulse centre, is 0.01318 vs 0.01323
  (silicone, N = 256), 0.00714 vs 0.00735 (silicone, N = 512) and 0.01539 vs
  0.01589 (water): within 0.4–3%. The raw value 0.5 ms after the pulse is
  4–11% high, because B drains the velocity on a time m_a/B ≈ 1.5–3 ms. The
  impulse response (`contact1d_pulse_*.png`) is a single overdamped dip with
  one small overshoot. That is the critically damped bath of §1b, seen directly.
* **Rigid plastic droplet:** never releases (silicone, V = 10–300 cm/s), as
  derived above.
* **HQA spring model** (first contact, V = 10 cm/s, silicone, N = 256,
  m_a/m = 3.62):

| t_c target | ζ | measured contact | e measured | e two-body | e lumped |
|---|---|---|---|---|---|
| 1.5 ms | 0 | 1.56 ms | 0.55 | 0.57 | 0.51 |
| 3.0 | 0 | 3.28 | 0.55 | 0.57 | 0.48 |
| 4.5 | 0 | 5.25 | 0.56 | 0.57 | 0.53 |
| 6.0 | 0 | 7.44 | 0.58 | 0.57 | 0.58 |
| 11 | 0 | 15.9 | 0.66 | 0.57 | 0.68 |
| 3.0 | 0.1 | 3.38 | 0.32 | 0.37 | 0.26 |
| 4.5 | 0.1 | 5.56 | 0.31 | 0.37 | 0.30 |
| 3.0 | 0.2 | 3.59 | 0.15 | 0.23 | 0.11 |
| 4.5 | 0.2 | 6.28 | 0.11 | 0.23 | 0.11 |
| 6.0 | 0.2 | sticks | 0 | 0.23 | sticks |

For water-like (m_a/m = 2.13): ζ = 0 gives e = 0.35–0.53 (3 ms: 0.40). ζ = 0.2
gives e = 0.03 at 1.5–3 ms, and the droplet sticks at ≥ 4.5 ms.

N = 512 sensitivity: see §4.

## 3. Implication for the (2,1) band

* The (2,1) band of `RESULTS_damped.md` sits at t_c = 4.5 ms, ζ = 0.2
  (ω t_c = 2.26). On a flat bath this setting is an **almost plastic** impact:
  e = 0.11 with a 6.3 ms contact (ω t_c,actual ≈ 3.2). The other (2,1) settings
  are 3 ms/ζ = 0.1 (e = 0.32), 3 ms/ζ = 0.15 (e ≈ 0.2, interpolated) and 6 ms/ζ = 0.2 (sticks
  on a flat bath). The (2,1) mode appears when the flat-bath e is about
  0.1–0.3. Lift-off is then supplied by the drive.
* A self-consistent 1D model needs **no added contact damping to represent
  radiation**, because the solver already radiates: B ≈ 4.5 g/(s·cm) at
  80 Hz, ζ_bath ≈ 0.9. The undamped spring already gives e ≈ 0.55 for silicone
  (about 0.35 at s = R), set by m_a/m.
* The contact spring should carry only the droplet's deformation:
  t_c^HQA ≈ 1.6–3.2 ms, ω t_c ≈ 0.8–1.6. That is at or below the bottom of the
  scanned range (3 ms = 1.51). The static-bath estimate (11 ms, ω t_c ≈ 5.5) is
  **not** a consistent choice: it treats k_s as the contact spring, ignores
  M and B, and with the full bath produces a 16 ms contact, longer than a drive
  period.
* The quantity the dynamics is most sensitive to is **m_a/m ∝ (s/R)²**, and s is
  grid-limited at N = 256 (s = 1.34 R). That choice, rather than t_c, is the 1D
  modelling decision that most needs justifying.

## 4. Resolution sensitivity (N = 512)

At N = 512, s = max(R, 1.5 dx) = R for both fluids. Water is therefore
unchanged (s = R = 0.05 at both N), and its N = 512 numbers reproduce the
N = 256 ones to 3 digits: the solver is converged at fixed s. For silicone the
footprint shrinks from 0.0469 to 0.035, and everything that depends on s moves:

| silicone | N = 256 (s = 1.34 R) | N = 512 (s = R) |
|---|---|---|
| k_s continuum / box (measured) | 382 / 403.08 (403.08) | 354 / 372.16 (372.16) |
| m_a, m_a/m | 0.0132, 3.62 | 0.0073, 2.01 |
| B at 80 Hz, ζ_bath | 4.54, 0.89 | 4.18, 1.06 |
| rigid droplet | sticks, V ≤ 300 | sticks, V ≤ 100 (e < 1e-4 at 300) |
| spring 3 ms, ζ = 0: contact, e | 3.28 ms, 0.55 | 3.53 ms, 0.36 |
| spring 3 ms, ζ = 0.1 | 3.38 ms, 0.32 | 3.80 ms, 0.17 |
| spring 3 ms, ζ = 0.2 | 3.59 ms, 0.15 | sticks |
| spring 4.5 ms, ζ = 0.2 | 6.28 ms, 0.11 | sticks |

So the flat-bath restitution of a given (t_c, ζ) roughly halves when s goes
from 1.34 R to R, and the (2,1)-band setting (4.5 ms, ζ = 0.2) becomes a
sticking contact. The (2,1) band of `RESULTS_damped.md` was found at N = 256
(s = 1.34 R) and should not be expected to sit at the same (t_c, ζ) at another
resolution. If the band is really controlled by the flat-bath e (≈ 0.1–0.3),
then at s = R it should move to ζ ≈ 0.05–0.1 at t_c = 3–4.5 ms. **This is an
inference from the flat-bath numbers. It was not tested with shaking.**
