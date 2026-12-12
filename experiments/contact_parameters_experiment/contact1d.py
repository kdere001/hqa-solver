"""
What contact parameters does a 1D (line-load) free surface actually imply?

WHY THIS FILE EXISTS
--------------------
The droplet-bath contact in HQA.py is a linear spring k = mu (pi/t_c)^2 (+ an
optional dashpot), with mu = m m_a/(m + m_a) the droplet/added-mass reduced
mass and t_c = 3 ms (later 4.5 ms) borrowed from 3D experiments.  Our fluid is
2D (x, z): the free surface is 1D and the droplet is a cylinder.  In 3D the
Molacek-Bush contact law is a LOGARITHMIC spring because the 2D-surface Green's
function is logarithmic; on a 1D surface the static response to a line load is
exp(-|x|/l_c).  So the worry is that the model mixes 1D waves with 3D contact
parameters.  A back-of-envelope estimate (k ~ 2 sigma/l_c ~ 280, t_c ~ 11 ms)
suggested the 3D numbers are far off.

This file makes that rigorous (derivation: contact1d_derivation.md) and checks
it against the solver on a FLAT pool:

  theory   closed forms: static stiffness k_s, added mass m_a, the bath
           response function chi(Omega) and impedance Z = 1/chi =
           k_s - M(Omega) Omega^2 - i Omega B(Omega) (stiffness, inertia,
           radiation dashpot), lumped three-element predictions, and the
           two-body "fast collision" restitution of the spring model.
  static   slowly ramped load F G_s on the solver -> read deflection -> k_s.
  pulse    short pressure pulse -> read impulse response K(t) vs the modal
           theory; early-time slope -> m_a; Laplace transform of the record
           -> chi(Omega + i eps) vs the continuum formula.
  rigid    rigid, perfectly plastic droplet with a unilateral (F >= 0)
           contact: the parameter-free bath-only t_c and restitution.
  spring   HQA's own DropSystem/ContactModel (mode "real") dropped on the flat
           bath for a sweep of t_c and zeta: contact time and restitution vs
           the two-body prediction.

Everything is at gamma = 0 (no shaking) and nu = 0 unless stated, depth
H = 0.4234 (the side-cavity depth used by flat_reference.py), L = 8.

Run (single process, ~2-4 min total at N = 256, about 2x that with --N 512):
    OPENBLAS_NUM_THREADS=1 python experiments/contact_parameters_experiment/contact1d.py --all
    OPENBLAS_NUM_THREADS=1 python experiments/contact_parameters_experiment/contact1d.py --all --N 512
    python experiments/contact_parameters_experiment/contact1d.py --theory      # closed forms only
Outputs: contact1d_results_N<N>.json, contact1d_pulse_<fluid>_N<N>.png,
         contact1d_rigid_<fluid>_N<N>.png
"""
import argparse
import json
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                      # noqa: E402
from numpy.fft import fft, fftfreq                                # noqa: E402
from scipy.integrate import quad                                        # noqa: E402
from scipy.special import erfcx                                         # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from HQA import (PhysicalParams, InitialConditions, WaveSimulation,      # noqa: E402
                 DropSystem, ContactModel, ComputationalParams, Simulation,
                 PressureKernel, create_flat_pool, second_derivative)

G0, L, H = 981.0, 8.0, 0.4234
F_DRIVE = 80.0
OMEGA_D = 2 * np.pi * F_DRIVE

FLUIDS = {
    "silicone": dict(R=0.035, rho_d=0.949, rho=0.949, sigma=20.6),
    "water": dict(R=0.05, rho_d=0.95, rho=1.0, sigma=70.0),
}


_trapz = getattr(np, "trapezoid", None) or np.trapz


# ============================================================
# THEORY (continuum, infinite domain unless stated)
# ============================================================

def cap_length(f):
    return np.sqrt(f["sigma"] / (f["rho"] * G0))


def kernel_width(f, N):
    """HQA's default footprint width: max(R, 1.5 dx)."""
    return max(f["R"], 1.5 * L / N)


def drop_mass(f):
    return f["rho_d"] * np.pi * f["R"] ** 2


def ks_continuum(s, f):
    """1/k_s = (1/2pi) int e^{-s^2k^2}/(rho g + sigma k^2) dk
             = (l_c/2sigma) e^{b^2} erfc(b),  b = s/l_c.   Depth-independent."""
    lc = cap_length(f)
    return 2 * f["sigma"] / lc / erfcx(s / lc)


def ma_continuum(s, f, h=H):
    """m_a = rho/<G, D G>,  <G,DG> = (1/pi) int k tanh(kh) e^{-s^2k^2} dk."""
    val = quad(lambda k: k * np.tanh(k * h) * np.exp(-(s * k) ** 2), 0, np.inf)[0]
    return f["rho"] / (val / np.pi)


def omega2(k, f, h=H):
    return (G0 * k + f["sigma"] / f["rho"] * k ** 3) * np.tanh(k * h)


def _kstar(Om, f, h=H):
    """Complex root k of omega(k)^2 = Om^2 continued from the real branch."""
    # real-axis starting guess
    kr = 1.0
    for _ in range(200):
        F = omega2(kr, f, h) - (Om.real ** 2)
        dF = (omega2(kr * (1 + 1e-7), f, h) - omega2(kr, f, h)) / (kr * 1e-7)
        kr = abs(kr - F / dF)
    k = complex(kr)
    for _ in range(100):
        F = omega2(k, f, h) - Om ** 2
        dk = 1e-7 * abs(k)
        dF = (omega2(k + dk, f, h) - omega2(k - dk, f, h)) / (2 * dk)
        step = F / dF
        k -= step
        if abs(step) < 1e-13 * abs(k):
            break
    return k


def chi(Om, s, f, h=H):
    """
    Bath compliance seen through the kernel: read deflection (positive DOWN)
    per unit force, d^(Om) = chi(Om) F^(Om), time dependence e^{-i Om t}.

        chi(Om) = (1/pi) int_0^inf  f(k) / (omega(k)^2 - (Om + i0)^2) dk,
        f(k)    = e^{-s^2 k^2} k tanh(kh) / rho

    Im Om > 0: direct quadrature.  Real Om: principal value plus the Plemelj
    half-residue  i f(k*)/(2 Om c_g(k*)),  omega(k*) = Om  (radiation).
    """
    Om = complex(Om)
    rho = f["rho"]
    fk = lambda k: np.exp(-(s * k) ** 2) * k * np.tanh(k * h) / rho
    kmax = 12.0 / s
    if Om.imag > 0:
        kk = np.linspace(0, kmax, 400001)
        return _trapz(fk(kk) / (omega2(kk, f, h) - Om ** 2), kk) / np.pi
    Om = Om.real
    if Om == 0:
        return quad(lambda k: fk(k) / omega2(k, f, h), 0, kmax, limit=400)[0] / np.pi
    kr = _kstar(complex(Om), f, h).real
    pv = _pv(fk, Om, kr, f, h, kmax) / np.pi
    return pv + 1j * fk(kr) / (2 * Om * _domega(kr, f, h))


def _pv(fk, Om, kr, f, h, kmax):
    """Principal value of int_0^kmax fk/(omega^2 - Om^2) dk (Cauchy weight)."""
    lim = fk(kr) / (2 * np.sqrt(omega2(kr, f, h)) * _domega(kr, f, h))

    def smooth(k):
        dk = k - kr
        if abs(dk) < 1e-9 * kr:
            return lim
        return fk(k) * dk / (omega2(k, f, h) - Om ** 2)
    a = quad(smooth, 0, 2 * kr, weight="cauchy", wvar=kr, limit=400)[0]
    b = quad(lambda k: fk(k) / (omega2(k, f, h) - Om ** 2), 2 * kr, kmax, limit=400)[0]
    return a + b


def _domega(k, f, h=H):
    """Group velocity c_g = d omega / dk."""
    dk = 1e-7 * k
    return (np.sqrt(omega2(k + dk, f, h)) - np.sqrt(omega2(k - dk, f, h))) / (2 * dk)


def impedance(Om, s, f, h=H):
    """
    Z = 1/chi written as  Z = k_s - M(Om) Om^2 - i Om B(Om):
    returns (M, B).  M(inf) = m_a, Z(0) = k_s, B = Im chi/(Om |chi|^2) is the
    radiation dashpot.  B(0) = k_s^2 / (2 rho g sqrt(g h))  (shallow-water
    radiation from the far field).
    """
    ks = ks_continuum(s, f)
    Z = 1.0 / chi(Om, s, f, h)
    return (ks - Z.real) / Om ** 2, -Z.imag / Om


def B_low(s, f, h=H):
    return ks_continuum(s, f) ** 2 / (2 * f["rho"] * G0 * np.sqrt(G0 * h))


def dry_restitution(zeta, n=40000):
    """Clipped linear spring+dashpot on a rigid wall (HQA's force law):
    relative-velocity restitution and contact duration / (pi/omega_0)."""
    w0, x, v, dt, t = 1.0, 0.0, 1.0, 8 * np.pi / n, 0.0
    c = 2 * zeta * w0
    while True:
        a = -max(w0 ** 2 * x + c * v, 0.0)
        v += a * dt
        x += v * dt
        t += dt
        if x < 0:
            return -v, t / np.pi


def fast_collision_e(m, ma, e_dry):
    """Droplet velocity after a short two-body collision with the free slug
    m_a (bath spring and radiation negligible on that time scale), as a
    fraction of the impact speed, positive up.  Rebound needs e_dry > m/m_a."""
    return (ma * e_dry - m) / (m + ma)


def lumped_drop(m, kc, c, ks, M, B, V, g=G0, rigid=False, T=0.2, n=400000):
    """
    Three-element bath (k_s, M, B) under a droplet m.  Down positive.
      spring:  m x1'' = m g - F,  M x2'' = F - k_s x2 - B x2',
               F = max(kc (x1-x2) + c (x1-x2)', 0), contact while x1 > x2.
      rigid :  plastic impulse, then (m+M) x'' = m g - k_s x - B x',
               F = m (g - x''), release when F < 0.
    Returns (contact time, restitution = upward droplet speed / V) or
    (None, None) if the droplet never leaves within T.
    """
    dt = T / n
    if rigid:
        x, v = 0.0, m * V / (m + M)
        for i in range(n):
            a = (m * g - ks * x - B * v) / (m + M)
            if m * (g - a) < 0:
                return i * dt, -v / V
            v += a * dt
            x += v * dt
        return None, None
    x1, v1, x2, v2 = 0.0, V, 0.0, 0.0
    for i in range(n):
        d, dd = x1 - x2, v1 - v2
        F = max(kc * d + c * dd, 0.0)
        v1 += dt * (g - F / m)
        v2 += dt * (F - ks * x2 - B * v2) / M
        x1 += dt * v1
        x2 += dt * v2
        if x1 < x2 and i > 10:
            return i * dt, -v1 / V
    return None, None


def lumped_spring_prediction(m, t_c, zeta, s, f, ma_disc, V=10.0):
    """HQA spring (k = mu (pi/t_c)^2, c = 2 zeta mu pi/t_c, mu from the
    DISCRETE m_a) against the lumped bath with (M, B) evaluated at the
    collision frequency, iterated to self-consistency."""
    mu = m * ma_disc / (m + ma_disc)
    w0 = np.pi / t_c
    kc, c = mu * w0 ** 2, 2 * zeta * mu * w0
    ks = ks_continuum(s, f)
    Om = w0
    for _ in range(6):
        M, B = impedance(Om, s, f)
        tcon, e = lumped_drop(m, kc, c, ks, M, B, V, T=0.05, n=100000)
        if tcon is None:
            break
        Om = np.pi / tcon
    return tcon, e, M, B


def theory(fluid, N):
    f = FLUIDS[fluid]
    s = kernel_width(f, N)
    m = drop_mass(f)
    ks = ks_continuum(s, f)
    ma = ma_continuum(s, f)
    lc = cap_length(f)
    table = {}
    for Om in (20.0, 50.0, 100.0, 200.0, OMEGA_D, 1000.0, 2000.0, 4000.0):
        M, B = impedance(Om, s, f)
        table[f"{Om:.0f}"] = dict(k_wave=_kstar(complex(Om), f).real, M=M, B=B,
                                  ReZ=ks - M * Om ** 2)
    Bd = table[f"{OMEGA_D:.0f}"]["B"]
    out = dict(
        fluid=fluid, N=N, s=s, l_c=lc, m=m, k_s=ks, k_s_point=2 * f["sigma"] / lc,
        k_s_hydrostatic=2 * np.sqrt(np.pi) * f["rho"] * G0 * s,
        m_a=ma, m_a_deep=2 * np.pi * f["rho"] * s ** 2, ma_over_m=ma / m,
        B_low=B_low(s, f), impedance_table=table,
        tc_static_m=np.pi * np.sqrt(m / ks),
        tc_static_mplusma=np.pi * np.sqrt((m + ma) / ks),
        zeta_bath_low=B_low(s, f) / (2 * np.sqrt(ks * (m + ma))),
        zeta_bath_drive=Bd / (2 * np.sqrt(ks * (m + ma))),
        tau_m_over_B_drive=m / Bd,
        rigid_lumped_V10=lumped_drop(m, 0, 0, ks, ma, Bd, 10.0, rigid=True),
        rigid_lumped_V100=lumped_drop(m, 0, 0, ks, ma, Bd, 100.0, rigid=True),
        tc_MB_scale=np.sqrt(f["rho_d"] * f["R"] ** 3 / f["sigma"]),
        tc_2D_rayleigh_n2=np.pi * np.sqrt(f["rho_d"] * f["R"] ** 3 / (6 * f["sigma"])),
    )
    return out


# ============================================================
# SOLVER HELPERS
# ============================================================

def make_wave(fluid, N, nu=0.0):
    f = FLUIDS[fluid]
    pool = create_flat_pool(L, H)
    phys = PhysicalParams(sigma=f["sigma"], rho=f["rho"], nu=nu, g0=G0,
                          gamma=0.0, Omega=OMEGA_D)
    z = np.zeros(N)
    return WaveSimulation(pool=pool, physical=phys, N=N,
                          init=InitialConditions(z.copy(), z.copy()))


def make_kernel(wave, s):
    return PressureKernel(X_s=wave.X_s, L=L, dx=wave.dx, s=s)


def ks_discrete(wave, w, nu=0.0):
    """Exact static stiffness of the DISCRETE periodic problem (k = 0 mode
    frozen by volume conservation).  nu > 0 adds the model's viscous term
    4 nu^2 k^4 / D to the symbol (steady state of the Dias-type damping)."""
    p = wave.physical
    k = 2 * np.pi * fftfreq(wave.N, d=wave.dx)
    W = wave.dx * fft(w)
    D = np.abs(k) * np.tanh(np.abs(k) * H)
    mask = k != 0
    sym = p.rho * p.g0 + p.sigma * k[mask] ** 2
    if nu > 0:
        sym = sym + p.rho * 4 * nu ** 2 * k[mask] ** 4 / D[mask]
    return 1.0 / (np.sum(np.abs(W[mask]) ** 2 / sym) / L)


def chi_discrete(wave, w, z):
    """chi(z) of the discrete periodic problem (what the solver integrates)."""
    p = wave.physical
    k = 2 * np.pi * fftfreq(wave.N, d=wave.dx)
    W2 = np.abs(wave.dx * fft(w)) ** 2
    D = np.abs(k) * np.tanh(np.abs(k) * H)
    om2 = D * (p.g0 + p.sigma / p.rho * k ** 2)
    mask = k != 0
    return np.sum(W2[mask] * D[mask] / p.rho / (om2[mask] - z ** 2)) / L


def modal_response(wave, w, Ft_hat_fn, t):
    """Read displacement (positive UP) for a load F(t) w, from the discrete
    modal theory: e(t) = -(1/L) sum |W_k|^2 (D_k/rho) [sin(omega_k .)/omega_k * F](t)."""
    p = wave.physical
    k = 2 * np.pi * fftfreq(wave.N, d=wave.dx)
    W2 = np.abs(wave.dx * fft(w)) ** 2
    D = np.abs(k) * np.tanh(np.abs(k) * H)
    om = np.sqrt(D * (p.g0 + p.sigma / p.rho * k ** 2))
    mask = k != 0
    return -np.array([np.sum(W2[mask] * D[mask] / p.rho * Ft_hat_fn(om[mask], tt))
                      for tt in t]) / L


# ============================================================
# NUMERICAL EXPERIMENTS
# ============================================================

def run_static(fluid, N, nu=0.0, T_ramp=2.0, T_hold=3.0, dt=1e-4):
    """Smoothly ramp F = m g (any F: linear), hold, average the read."""
    f = FLUIDS[fluid]
    wave = make_wave(fluid, N, nu)
    s = kernel_width(f, N)
    ker = make_kernel(wave, s)
    w = ker.weights(0.0)
    F0 = drop_mass(f) * G0

    def F(t):
        if t >= T_ramp:
            return F0
        return F0 * np.sin(0.5 * np.pi * t / T_ramp) ** 2

    # explicit-step stability: wave CFL at Nyquist and the viscous term
    kmax = np.pi / wave.dx
    om_max = np.sqrt(kmax * (G0 + f["sigma"] / f["rho"] * kmax ** 2))
    dt = min(dt, 0.5 / om_max, 0.25 / (2 * nu * kmax ** 2) if nu > 0 else dt)
    n = int((T_ramp + T_hold) / dt)
    reads = []
    for i in range(n):
        t = i * dt
        wave.step(dt, F(t) * w, F(t + dt) * w)
        if wave.t > T_ramp:
            reads.append(ker.read(w, wave.eta))
    reads = np.array(reads)
    k_meas = F0 / (-reads.mean())
    return dict(nu=nu, F0=F0, read_mean=reads.mean(), read_std=reads.std(),
                k_s_meas=k_meas, k_s_discrete=ks_discrete(wave, w, nu),
                k_s_discrete_nu0=ks_discrete(wave, w, 0.0),
                k_s_continuum=ks_continuum(s, f))


def run_pulse(fluid, N, V=10.0, tau=1.25e-4, T=0.2, eps=30.0):
    """Gaussian force pulse of impulse J = m V; read response vs modal theory."""
    f = FLUIDS[fluid]
    wave = make_wave(fluid, N, 0.0)
    s = kernel_width(f, N)
    ker = make_kernel(wave, s)
    w = ker.weights(0.0)
    J = drop_mass(f) * V
    t0 = 6 * tau
    dt = 1e-3 * wave.dx

    def F(t):
        return J * np.exp(-0.5 * ((t - t0) / tau) ** 2) / (np.sqrt(2 * np.pi) * tau)

    n = int(T / dt)
    ts, es, eds = [], [], []
    for i in range(n):
        t = i * dt
        wave.step(dt, F(t) * w, F(t + dt) * w)
        ts.append(wave.t)
        es.append(ker.read(w, wave.eta))
        eds.append(ker.read(w, wave.pool.dton(wave.phi)))
    ts, es, eds = map(np.array, (ts, es, eds))

    # modal theory for a (full) Gaussian pulse: [sin(om .)/om * F](t) =
    # J e^{-om^2 tau^2/2} sin(om (t - t0))/om  for t >> t0 - few tau
    def kern(om, tt):
        return J * np.exp(-0.5 * (om * tau) ** 2) * np.sin(om * (tt - t0)) / om
    sub = slice(0, n, 20)
    e_th = modal_response(wave, w, kern, ts[sub])
    late = ts[sub] > t0 + 4 * tau
    err = np.linalg.norm((es[sub] - e_th)[late]) / np.linalg.norm(e_th[late])

    # added mass from the velocity just after the pulse, extrapolated back to
    # the pulse centre (radiation starts draining it at once: B/m_a ~ 1/ms)
    i_after = np.searchsorted(ts, t0 + 4 * tau)
    sel = (ts > t0 + 4 * tau) & (ts < t0 + 4 * tau + 4e-4)
    pfit = np.polyfit(ts[sel] - t0, eds[sel], 2)
    ma_extrap = -J / pfit[-1]
    ma_meas = -J / eds[i_after]
    ma_kernel = ker.added_mass(wave.pool, f["rho"])
    # finite-pulse correction from the modal theory itself
    def kern_dot(om, tt):
        return J * np.exp(-0.5 * (om * tau) ** 2) * np.cos(om * (tt - t0))
    edot_th = modal_response(wave, w, kern_dot, [ts[i_after]])[0]
    # bath compliance chi(Om + i eps) from the solver record vs continuum theory
    chis = {}
    for Om in (0.0, 50.0, 100.0, 200.0, OMEGA_D, 1000.0, 2000.0):
        z = Om + 1j * eps
        Fh = J * np.exp(1j * z * t0 - 0.5 * (z * tau) ** 2)
        num = _trapz(-es * np.exp(1j * z * ts), ts)
        cs = num / Fh
        ct = chi(z, s, f)
        cd = chi_discrete(wave, w, z)
        chis[f"{Om:.0f}"] = dict(solver=[cs.real, cs.imag], theory=[ct.real, ct.imag],
                                 rel_diff=abs(cs - ct) / abs(ct),
                                 rel_diff_vs_box_theory=abs(cs - cd) / abs(cd))
    return dict(J=J, tau=tau, eps=eps, chi_check=chis,
                rel_err_vs_modal=err, m_a_from_pulse=ma_meas,
                m_a_from_pulse_extrapolated=ma_extrap,
                m_a_from_pulse_theory=-J / edot_th, m_a_kernel=ma_kernel,
                m_a_continuum=ma_continuum(s, f),
                _t=ts[sub].tolist(), _e=es[sub].tolist(), _e_th=e_th.tolist())


def rigid_contact(fluid, N, V, bilateral=False, T=0.08, kernel_s=None):
    """
    Rigid droplet, NO spring: while in contact its bottom IS the read surface.
    Impact is perfectly plastic (impulse J = mu V spread as phi -= J w/rho).
    Contact force from the acceleration constraint
        F = mu (g + read(w, D(-g eta + sigma/rho eta_xx)))
    and (unilateral) release when F < 0.  Returns the time series.
    """
    f = FLUIDS[fluid]
    wave = make_wave(fluid, N, 0.0)
    p = wave.physical
    s = kernel_s or kernel_width(f, N)
    ker = make_kernel(wave, s)
    w = ker.weights(0.0)
    m = drop_mass(f)
    ma = ker.added_mass(wave.pool, p.rho)          # exact discrete
    mu = m * ma / (m + ma)
    dt = 1e-3 * wave.dx

    def force():
        acc_free = ker.read(w, wave.pool.dton(-p.g0 * wave.eta
                                              + p.sigma / p.rho * second_derivative(wave.eta, L)))
        return mu * (p.g0 + acc_free)

    J = mu * V
    wave.phi = wave.phi - J * w / p.rho
    Fn = force()
    ts, es, Fs = [0.0], [0.0], [Fn]
    n = int(T / dt)
    sep = None
    for i in range(n):
        wave.kick(dt / 2, Fn * w)
        wave.drift(dt)
        Fn = force()
        if not bilateral and Fn < 0:
            Fn = 0.0
        wave.kick(dt / 2, Fn * w)
        ts.append(wave.t)
        es.append(ker.read(w, wave.eta))
        Fs.append(Fn)
        if not bilateral and Fn == 0.0:
            v_up = ker.read(w, wave.pool.dton(wave.phi))
            sep = (wave.t, v_up)
            break
    return dict(t=np.array(ts), e=np.array(es), F=np.array(Fs), sep=sep,
                m=m, m_a=ma, mu=mu, V=V, s=s)


def spring_drop(fluid, N, t_c, zeta, V=10.0, T=0.06):
    """HQA's own spring model (mode "real", no ghost) on the flat bath."""
    f = FLUIDS[fluid]
    wave = make_wave(fluid, N, 0.0)
    m = drop_mass(f)
    ds = DropSystem(model=ContactModel(k=1.0, mode="real"))
    gap = 2e-4
    d = ds.add_drop(0.0, f["R"] + gap, 0.0, -np.sqrt(V ** 2 - 2 * G0 * gap),
                    radius=f["R"], density=f["rho_d"])
    ds.bind(wave)
    ma = ds.added_mass
    mu = m * ma / (m + ma)
    w0 = np.pi / t_c
    ds.model.k = mu * w0 ** 2
    ds.model.c = 2 * zeta * mu * w0
    sim = Simulation(wave=wave, drops=ds,
                     comp=ComputationalParams(N=N, T=T, save_every=1, dt_factor=1e-3))
    ds.update_forces(wave)
    n = int(T / sim.dt)
    t_on = t_off = v_in = v_out = None
    prev_v = d.vy
    for i in range(n):
        sim.step()
        if d.contact and t_on is None:
            t_on, v_in = wave.t, prev_v
        if t_on is not None and not d.contact and t_off is None:
            t_off, v_out = wave.t, d.vy
            break
        prev_v = d.vy
    e_dry, frac = dry_restitution(zeta)
    return dict(t_c_target=t_c, zeta=zeta, k=ds.model.k, c=ds.model.c, m_a=ma,
                contact=None if t_off is None else t_off - t_on,
                e=None if v_out is None else v_out / (-v_in),
                e_pred_fast=fast_collision_e(m, ma, e_dry),
                contact_pred_fast=frac * t_c, e_dry=e_dry)


# ============================================================
# DRIVER
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--theory", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    N = a.N
    res = {}
    for fl in FLUIDS:
        th = theory(fl, N)
        res[fl] = {"theory": th}
        print(f"\n=== {fl}, N={N} ===")
        for kk, vv in th.items():
            print(f"  {kk:22s} {vv}")
    if a.theory:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for fl in FLUIDS:
        R = res[fl]
        th = R["theory"]
        print(f"\n--- {fl}: static ---")
        R["static"] = [run_static(fl, N, nu) for nu in (0.0, 0.16)]
        for r in R["static"]:
            print("  ", {k: v for k, v in r.items()})

        print(f"--- {fl}: pulse ---")
        pu = run_pulse(fl, N)
        R["pulse"] = {k: v for k, v in pu.items() if not k.startswith("_")}
        print("  ", R["pulse"])
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.plot(np.array(pu["_t"]) * 1e3, np.array(pu["_e"]) * 1e4, label="solver")
        ax.plot(np.array(pu["_t"]) * 1e3, np.array(pu["_e_th"]) * 1e4, "--",
                label="modal theory")
        ax.set_xlabel("t [ms]")
        ax.set_ylabel(r"read $\langle G_s,\eta\rangle$ [$\mu$m]")
        ax.set_title(f"{fl}: response to a {pu['tau']*1e3:.2f} ms pulse, J = mV")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(_HERE, f"contact1d_pulse_{fl}_N{N}.png"), dpi=130)
        plt.close(fig)

        print(f"--- {fl}: rigid plastic, unilateral ---")
        R["rigid"] = []
        fig, ax = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
        for V in (10.0, 30.0, 100.0, 300.0):
            rc = rigid_contact(fl, N, V=V, bilateral=False, T=0.15)
            i_max = int(np.argmin(rc["e"]))
            row = dict(V=V, t_c=None if rc["sep"] is None else rc["sep"][0],
                       e=None if rc["sep"] is None else rc["sep"][1] / V,
                       v_after_impulse_over_V=rc["m"] / (rc["m"] + rc["m_a"]),
                       max_depth=-rc["e"][i_max], t_max_depth=rc["t"][i_max],
                       static_depth=rc["m"] * G0 / th["k_s"], F_min=rc["F"].min())
            R["rigid"].append(row)
            print("  ", row)
            ax[0].plot(rc["t"] * 1e3, rc["e"] * 1e4 / V * 10, label=f"V = {V:.0f}")
            ax[1].plot(rc["t"] * 1e3, rc["F"] / (rc["m"] * G0))
        ax[0].set_ylabel(r"read $\eta$ x (10/V) [$\mu$m]")
        ax[1].set_ylabel(r"$F_N / mg$")
        ax[1].set_xlabel("t [ms]")
        ax[0].legend(fontsize=8)
        ax[0].set_title(f"{fl}: rigid plastic droplet, no spring (N={N})")
        fig.tight_layout()
        fig.savefig(os.path.join(_HERE, f"contact1d_rigid_{fl}_N{N}.png"), dpi=130)
        plt.close(fig)

        print(f"--- {fl}: HQA spring model ---")
        R["spring"] = []
        for t_c in (1.5e-3, 3e-3, 4.5e-3, 6e-3, 11e-3, 20e-3):
            for zeta in (0.0, 0.1, 0.2):
                sd = spring_drop(fl, N, t_c, zeta, T=0.08)
                lt, le, lM, lB = lumped_spring_prediction(
                    drop_mass(FLUIDS[fl]), t_c, zeta, th["s"], FLUIDS[fl], sd["m_a"])
                sd.update(contact_pred_lumped=lt, e_pred_lumped=le, M_lumped=lM,
                          B_lumped=lB)
                R["spring"].append(sd)
                print("  ", {k: (round(v, 5) if isinstance(v, float) else v)
                             for k, v in sd.items()})

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, complex):
            return [o.real, o.imag]
        return o
    with open(os.path.join(_HERE, f"contact1d_results_N{N}.json"), "w") as fh:
        json.dump(clean(res), fh, indent=1)


if __name__ == "__main__":
    main()
