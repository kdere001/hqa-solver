"""
Task B1/B4: the free-bouncing silicone droplet on a FLAT, deep, LONG periodic
1D bath.  Does (2,1) exist only well below Gamma_F, and is what lies above it
chaotic, and does the droplet ever walk?

Physics is exactly HQA.py's (flat pool -> spectral DtoN |k| tanh(|k| H), the
same Stormer-Verlet kick/drift, the same viscous terms 2 nu d_xx on eta and
phi, the same DropSystem/ContactModel in "real" mode) plus damped_bounce.py's
dashpot and Molacek-Bush contact drag.  Nothing in HQA.py is edited:

  * FastFlatWave  subclasses WaveSimulation and only caches the Fourier
    multipliers (HQA's second_derivative/DtoN rebuild fftfreq every call and use
    complex FFTs).  Same arithmetic, verified to round-off by --selftest.
  * DampedDropSystem is imported from damped_bounce.py.

Discretisation: DX = 0.03125 (the cavity runs' value, so the footprint
s = max(R, 1.5 DX) = 0.0469 is the same as there), DT = 3.125e-5 s.
No sponge/absorbing layer exists in HQA.py; the domain is made long instead
(L = 24 cm ~ 50 lambda_F, N = 768), see REPORT.md for the decay-length estimate.

CLI (one process per call):
  --selftest                      FastFlatWave == WaveSimulation check
  --threshold                     flat-bath Gamma_F  -> threshold.json
  --run R TC ZETA FRAC            one droplet run    -> runs/*.npz
        [--load cyl|chan] [--T 10] [--vx0 0.8] [--dtfac 1] [--L 24] [--dxfac 1]
  --lyap R TC ZETA FRAC           twin-run FTLE      -> lyap/*.npz
"""
import argparse
import copy
import json
import os
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                       # noqa: E402
from numpy.fft import rfft, irfft, rfftfreq                              # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           os.path.join(_ROOT, "experiments", "trapped_walker_experiment"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from HQA import (PhysicalParams, InitialConditions, WaveSimulation,       # noqa: E402
                 ContactModel, PressureKernel, stokes_drag_per_length,
                 create_flat_pool, faraday_wavenumber)
from damped_bounce import DampedDropSystem, C_DRAG                        # noqa: E402

F_DRIVE, G0 = 80.0, 981.0
FL = dict(rho_d=0.949, rho=0.949, sigma=20.6, nu=0.16)   # silicone
H_FLAT = 0.5          # deep: tanh(k_F H) = 0.99999
L_DEF = 24.0
DX0 = 0.03125         # the cavity grid spacing
DT0 = 3.125e-5        # the cavity time step; 400 steps per drive period
H0 = 0.05             # release height of the drop bottom above z = 0
LAMBDA_F = 0.475      # silicone, 80 Hz
RUNS = os.path.join(_HERE, "runs")
LYAP = os.path.join(_HERE, "lyap")
THRESH = os.path.join(_HERE, "threshold.json")


class FastFlatWave(WaveSimulation):
    """WaveSimulation on a flat pool with cached real-FFT multipliers."""

    def __post_init__(self):
        super().__post_init__()
        assert not self.pool.is_mapped()
        k = 2 * np.pi * rfftfreq(self.N, d=self.pool.L / self.N)
        self._k2 = -k ** 2
        self._ik = 1j * k
        # HQA's complex-FFT derivative of a real field: the Nyquist bin of ik
        # multiplies a real coefficient by an imaginary number and np.real drops
        # it; with irfft the same happens (imag part of the Nyquist bin ignored).
        self._D = np.abs(k) * np.tanh(np.abs(k) * self.pool.H)

    def _d2(self, f):
        return irfft(self._k2 * rfft(f), n=self.N)

    def kick(self, half_dt, pressure=None):
        p = self.physical
        rhs = (-self.g_of_t() * self.eta
               + p.sigma / p.rho * self._d2(self.eta)
               + 2 * p.nu * self._d2(self.phi))
        if pressure is not None:
            rhs = rhs - pressure / p.rho
        self.phi = self.phi + half_dt * rhs

    def drift(self, dt):
        p = self.physical
        phi_z = irfft(self._D * rfft(self.phi), n=self.N)
        self.eta = self.eta + dt * (phi_z + 2 * p.nu * self._d2(self.eta))
        self.t += dt
        self._phi_z = phi_z
        return phi_z

    def eta_dot(self):
        return self._phi_z + 2 * self.physical.nu * self._d2(self.eta)

    def eta_x(self):
        return irfft(self._ik * rfft(self.eta), n=self.N)


class FastDrops(DampedDropSystem):
    """DampedDropSystem whose update_forces uses the wave's cached derivative.
    Logic copied verbatim from DropSystem.update_forces for mode == 'real'."""

    def update_forces(self, wave):
        assert self.model.mode == "real"
        from HQA import contact_force
        S = wave.eta
        S_x = wave.eta_x()
        P = None
        L = wave.pool.L
        for d in self.drops:
            d.x = (d.x + L / 2) % L - L / 2
            w = self.kernel.weights(d.x)
            d.e_read = self.kernel.read(w, S)
            d.slope = self.kernel.read(w, S_x)
            d.delta = d.e_read - (d.y - d.radius)
            if d.delta > 0.0:
                e_dot = self.kernel.read(w, wave.eta_dot()) + d.vx * d.slope
                F = contact_force(self.model, d.delta) + self.model.c * (e_dot - d.vy)
                d.F_N = max(F, 0.0)
                d.contact = True
            else:
                d.F_N = 0.0
                d.contact = False
            if d.F_N > 0.0:
                P = self.kernel.spread(w, d.F_N) if P is None else P + self.kernel.spread(w, d.F_N)
        self.pressure = P


def physical(gamma):
    return PhysicalParams(sigma=FL["sigma"], rho=FL["rho"], nu=FL["nu"], g0=G0,
                          gamma=gamma, Omega=2 * np.pi * F_DRIVE)


def grid(L=L_DEF, dxfac=1.0):
    dx = DX0 * dxfac
    N = int(round(L / dx))
    return L, N, L / N


def gamma_F(L=L_DEF, dxfac=1.0, dtfac=1.0):
    key = f"L{L:g}_dx{dxfac:g}_dt{dtfac:g}"
    with open(THRESH) as f:
        d = json.load(f)
    if key in d:
        return d[key]["gamma_F"]
    return d[f"L{L:g}_dx1_dt1"]["gamma_F"]


# ================================================================= threshold

def threshold(L=L_DEF, dxfac=1.0, dtfac=1.0, T=1.0, nmodes=8, iters=24):
    """Flat-bath Faraday threshold.  On a flat periodic pool the linear modes
    are exactly decoupled, so seed the 2*nmodes+1 box modes around k_F at once
    and bisect on the LARGEST individual growth rate (HQA.faraday_threshold
    seeds only the nearest mode; with the k^2 viscous term the minimum can sit
    one or two modes lower).  Growth measured over the second half of T."""
    L, N, dx = grid(L, dxfac)
    dt = DT0 * dtfac
    pool = create_flat_pool(L, H_FLAT)
    kF = faraday_wavenumber(physical(0.0), H_FLAT)
    nF = int(round(kF * L / (2 * np.pi)))
    modes = np.arange(nF - nmodes, nF + nmodes + 1)
    x = np.arange(-L / 2, L / 2, dx)[:N]
    eta0 = 1e-8 * np.cos(2 * np.pi * np.outer(modes, x) / L).sum(0)
    n = int(round(T / dt))
    half = n // 2

    def rates(gamma):
        w = FastFlatWave(pool=pool, physical=physical(gamma), N=N,
                         init=InitialConditions(eta0.copy(), np.zeros(N)))
        a_mid = None
        # amplitude envelope: use |eta_hat|^2 + (phi_hat-weighted) to avoid
        # the oscillation phase -- measure max over one Faraday period instead
        per = int(round(2 / F_DRIVE / dt))
        amps = []
        for i in range(n):
            w.step(dt)
            if i >= half - per and i < half:
                amps.append(np.abs(rfft(w.eta)[modes]))
            if i >= n - per:
                amps.append(np.abs(rfft(w.eta)[modes]))
        A = np.array(amps)
        a1, a2 = A[:per].max(0), A[per:].max(0)
        return np.log(a2 / a1) / (T - half * dt)

    lo, hi = 3.0, 9.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if rates(mid).max() > 0:
            hi = mid
        else:
            lo = mid
    gF = 0.5 * (lo + hi)
    r = rates(gF)
    k_modes = 2 * np.pi * modes / L
    return dict(gamma_F=gF, kF=kF, lambdaF=2 * np.pi / kF, nF=int(nF),
                k_crit=float(k_modes[np.argmax(r)]), L=L, N=N, dx=dx, dt=dt, H=H_FLAT,
                rates_at_gF=r.tolist(), modes=modes.tolist())


# ================================================================== build/run

def build(gamma, R, t_c, zeta, drag=True, load="cyl", x0=0.0, vx0=0.8, h0=H0,
          L=L_DEF, dxfac=1.0, W_over_lambda=1.5):
    L, N, dx = grid(L, dxfac)
    pool = create_flat_pool(L, H_FLAT)
    phys = physical(gamma)
    s = max(R, 1.5 * dx)
    X = np.arange(-L / 2, L / 2, dx)[:N]
    w0 = np.pi / t_c
    if load == "cyl":                      # damped_bounce.build
        rho_d = FL["rho_d"]
        m = rho_d * np.pi * R ** 2
        ma = PressureKernel(X, L, dx, s).added_mass(pool, phys.rho)
        mu = m * ma / (m + ma)
        model = ContactModel(k=mu * w0 ** 2, c=2 * zeta * mu * w0, mode="real",
                             kernel_sigma=s, air_drag=stokes_drag_per_length(R))
    elif load == "chan":                   # channel_lineload.build_free
        W = W_over_lambda * LAMBDA_F
        rho_d = FL["rho_d"] * 4.0 * R / (3.0 * W)
        m = rho_d * np.pi * R ** 2
        ma = PressureKernel(X, L, dx, s).added_mass(pool, phys.rho)
        mu = m
        model = ContactModel(k=m * w0 ** 2, c=2 * zeta * m * w0, mode="real",
                             kernel_sigma=s, air_drag=6 * np.pi * 1.81e-4 * R / W)
    else:
        raise ValueError(load)
    wave = FastFlatWave(pool=pool, physical=phys, N=N,
                        init=InitialConditions(np.zeros(N), np.zeros(N)))
    drops = FastDrops(model=model)
    drops.drag_coef = C_DRAG * np.sqrt(FL["rho"] * R / FL["sigma"]) if drag else 0.0
    drops.add_drop(x0, R + h0, vx0, 0.0, radius=R, density=rho_d)
    drops.bind(wave)
    drops.update_forces(wave)
    return wave, drops, dict(m=m, ma=ma, mu=mu, k=model.k, c=model.c, s=s, N=N, dx=dx, L=L)


def step(wave, drops, dt):
    g = wave.g_of_t()
    wave.kick(dt / 2, drops.pressure)
    drops.kick(dt / 2, g)
    wave.drift(dt)
    drops.drift(dt)
    drops.update_forces(wave)
    g1 = wave.g_of_t()
    wave.kick(dt / 2, drops.pressure)
    drops.kick(dt / 2, g1)


def integrate(wave, drops, T, dt, save_every=8, tag="", x_unwrap=True):
    """Returns subsampled trajectory, contact-onset times (delta>0 and F>0),
    and the state strobed once per drive period."""
    n = int(round(T / dt))
    per = int(round(1.0 / F_DRIVE / dt))
    d = drops.drops[0]
    nrec = n // save_every + 1
    rec = np.full((nrec, 6), np.nan)       # t, x(unwrapped), vx, y, vy, e_read
    strobe = []
    on_c, on_f = [], []
    prev_c, prev_f = d.contact, d.F_N > 0
    L = wave.pool.L
    xshift, xprev = 0.0, d.x
    j, blew = 0, np.nan
    t0 = time.time()
    for i in range(n):
        step(wave, drops, dt)
        c, f = d.contact, d.F_N > 0
        if c and not prev_c:
            on_c.append(wave.t)
        if f and not prev_f:
            on_f.append(wave.t)
        prev_c, prev_f = c, f
        if d.x - xprev > L / 2:
            xshift -= L
        elif d.x - xprev < -L / 2:
            xshift += L
        xprev = d.x
        if (i + 1) % save_every == 0:
            rec[j] = (wave.t, d.x + xshift, d.vx, d.y, d.vy, d.e_read)
            j += 1
        if (i + 1) % per == 0:
            strobe.append((wave.t, d.x + xshift, d.vx, d.y, d.vy, d.e_read))
        if not np.isfinite(d.y) or (i % 2000 == 0 and not np.isfinite(wave.eta).all()):
            blew = wave.t
            print(f"[{tag}] BLEW UP at t={blew:.4f}", flush=True)
            break
        if (i + 1) % int(round(2.0 / dt)) == 0:
            print(f"[{tag}] t={wave.t:6.2f} x={d.x + xshift:+.4f} vx={d.vx:+.3f} "
                  f"wall={time.time() - t0:6.1f}s", flush=True)
    return dict(rec=rec[:j], strobe=np.array(strobe), on_c=np.array(on_c),
                on_f=np.array(on_f), blew_up=blew, wall=time.time() - t0)


def run_name(R, t_c, zeta, frac, load="cyl", vx0=0.8, dtfac=1.0, L=L_DEF, dxfac=1.0,
             drag=True, T=None):
    s = f"R{R:.3f}_tc{t_c*1e3:.1f}_z{zeta:.2f}_f{frac:.3f}_{load}"
    if vx0 != 0.8:
        s += f"_vx{vx0:g}"
    if dtfac != 1.0:
        s += f"_dt{dtfac:g}"
    if dxfac != 1.0:
        s += f"_dx{dxfac:g}"
    if L != L_DEF:
        s += f"_L{L:g}"
    if not drag:
        s += "_nodrag"
    if T is not None:
        s += f"_T{T:g}"
    return s + ".npz"


def run(R, t_c, zeta, frac, load="cyl", T=10.0, vx0=0.8, dtfac=1.0, L=L_DEF,
        dxfac=1.0, drag=True, name_T=False):
    gF = gamma_F(L, dxfac, dtfac)
    gamma = frac * gF
    dt = DT0 * dtfac
    wave, drops, par = build(gamma, R, t_c, zeta, drag, load, vx0=vx0, L=L, dxfac=dxfac)
    tag = f"R={R} tc={t_c*1e3:.1f} z={zeta} f={frac:.3f} {load}"
    out = integrate(wave, drops, T, dt, save_every=max(1, int(round(8 / dtfac))), tag=tag)
    os.makedirs(RUNS, exist_ok=True)
    fn = os.path.join(RUNS, run_name(R, t_c, zeta, frac, load, vx0, dtfac, L, dxfac, drag,
                                     T if name_T else None))
    np.savez_compressed(fn, R=R, t_c=t_c, zeta=zeta, frac=frac, gamma=gamma,
                        gamma_F=gF, load=load, T=T, vx0=vx0, dt=dt, drag=drag,
                        eta_final=wave.eta, **par, **out)
    print(f"[{tag}] saved {os.path.basename(fn)}  wall {out['wall']:.0f}s", flush=True)


# ================================================================== Lyapunov

def drop_state(drops):
    d = drops.drops[0]
    return np.array([d.x, d.vx, d.y, d.vy])


def lyap(R, t_c, zeta, frac, load="cyl", T_pre=4.0, T_twin=3.0, eps=1e-8,
         n_starts=3, gap=3.0, dtfac=1.0, vx0=0.8):
    """Finite-time Lyapunov estimate from twin runs.  The reference run is
    integrated to T_pre; then, n_starts times (spaced by `gap`), a twin is
    deep-copied, its drop height is shifted by eps, and both are advanced in
    lock-step for T_twin.  Separation is recorded in drop state (x, vx, y, vy;
    velocities scaled by 1/Omega so all entries are lengths) and in eta (L2)."""
    gF = gamma_F(dtfac=dtfac)
    dt = DT0 * dtfac
    wave, drops, par = build(frac * gF, R, t_c, zeta, True, load, vx0=vx0)
    Om = 2 * np.pi * F_DRIVE
    scale = np.array([1.0, 1 / Om, 1.0, 1 / Om])
    for _ in range(int(round(T_pre / dt))):
        step(wave, drops, dt)
    per = int(round(1.0 / F_DRIVE / dt))
    curves = []
    for k in range(n_starts):
        w2, d2 = copy.deepcopy(wave), copy.deepcopy(drops)
        d2.drops[0].y += eps
        d2.update_forces(w2)
        sep_d, sep_e, tt = [], [], []
        n = int(round(T_twin / dt))
        for i in range(n):
            step(wave, drops, dt)
            step(w2, d2, dt)
            if (i + 1) % (per // 4) == 0:
                ds = (drop_state(drops) - drop_state(d2)) * scale
                ds[0] = (ds[0] + par["L"] / 2) % par["L"] - par["L"] / 2
                sep_d.append(np.linalg.norm(ds))
                sep_e.append(np.sqrt(par["dx"] * np.sum((wave.eta - w2.eta) ** 2)))
                tt.append((i + 1) * dt)
        curves.append((np.array(tt), np.array(sep_d), np.array(sep_e)))
        print(f"[lyap {R} {t_c} {zeta} {frac}] start {k}: final sep {sep_d[-1]:.3e}", flush=True)
        for _ in range(int(round(max(gap - T_twin, 0) / dt))):
            step(wave, drops, dt)
    os.makedirs(LYAP, exist_ok=True)
    fn = os.path.join(LYAP, f"lyap_R{R:.3f}_tc{t_c*1e3:.1f}_z{zeta:.2f}_f{frac:.3f}_{load}"
                      + (f"_dt{dtfac:g}" if dtfac != 1 else "") + ".npz")
    np.savez_compressed(fn, R=R, t_c=t_c, zeta=zeta, frac=frac, eps=eps, dt=dt,
                        t=np.array([c[0] for c in curves]),
                        sep_d=np.array([c[1] for c in curves]),
                        sep_e=np.array([c[2] for c in curves]))
    print(f"saved {fn}", flush=True)


# ================================================================== selftest

def selftest():
    L, N, dx = grid()
    pool = create_flat_pool(L, H_FLAT)
    rng = np.random.default_rng(0)
    X = np.arange(-L / 2, L / 2, dx)[:N]
    e0 = 1e-3 * np.exp(-X ** 2) * np.cos(13 * X)
    p0 = 1e-3 * rng.standard_normal(N)
    a = WaveSimulation(pool=pool, physical=physical(4.0), N=N,
                       init=InitialConditions(e0.copy(), p0.copy()))
    b = FastFlatWave(pool=pool, physical=physical(4.0), N=N,
                     init=InitialConditions(e0.copy(), p0.copy()))
    P = 50 * np.exp(-(X / 0.05) ** 2)
    for _ in range(400):
        a.step(DT0, P, P)
        b.step(DT0, P, P)
    print("wave: max|eta_a - eta_b| / max|eta| =",
          np.abs(a.eta - b.eta).max() / np.abs(a.eta).max())
    # drop: compare against the stock DampedDropSystem
    from damped_bounce import DampedDropSystem as DDS
    wa, da, _ = build(4.0, 0.035, 4.5e-3, 0.2)
    wb, db_, par = build(4.0, 0.035, 4.5e-3, 0.2)
    wa = WaveSimulation(pool=wb.pool, physical=wb.physical, N=wb.N,
                        init=InitialConditions(np.zeros(wb.N), np.zeros(wb.N)))
    dd = DDS(model=db_.model)
    dd.drag_coef = db_.drag_coef
    dd.add_drop(0.0, 0.035 + H0, 0.8, 0.0, radius=0.035, density=FL["rho_d"])
    dd.bind(wa)
    dd.update_forces(wa)
    t0 = time.time()
    for _ in range(6400):
        step(wa, dd, DT0)
    ta = time.time() - t0
    t0 = time.time()
    for _ in range(6400):
        step(wb, db_, DT0)
    tb = time.time() - t0
    print("drop (0.2 s): stock y, vx =", dd.drops[0].y, dd.drops[0].vx,
          " fast:", db_.drops[0].y, db_.drops[0].vx)
    print("eta rel diff:", np.abs(wa.eta - wb.eta).max() / np.abs(wa.eta).max())
    print(f"wall per simulated second: stock {ta/0.2:.1f} s, fast {tb/0.2:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--threshold", action="store_true")
    ap.add_argument("--run", nargs=4, type=float, metavar=("R", "TC", "ZETA", "FRAC"))
    ap.add_argument("--lyap", nargs=4, type=float, metavar=("R", "TC", "ZETA", "FRAC"))
    ap.add_argument("--load", default="cyl")
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--vx0", type=float, default=0.8)
    ap.add_argument("--dtfac", type=float, default=1.0)
    ap.add_argument("--dxfac", type=float, default=1.0)
    ap.add_argument("--L", type=float, default=L_DEF)
    ap.add_argument("--nodrag", action="store_true")
    ap.add_argument("--nameT", action="store_true")
    ap.add_argument("--tpre", type=float, default=4.0)
    ap.add_argument("--ttwin", type=float, default=3.0)
    ap.add_argument("--nstarts", type=int, default=3)
    a = ap.parse_args()
    if a.selftest:
        selftest()
    if a.threshold:
        d = {}
        if os.path.exists(THRESH):
            with open(THRESH) as f:
                d = json.load(f)
        r = threshold(a.L, a.dxfac, a.dtfac)
        d[f"L{a.L:g}_dx{a.dxfac:g}_dt{a.dtfac:g}"] = r
        print(json.dumps(r, indent=1))
        with open(THRESH, "w") as f:
            json.dump(d, f, indent=1)
    if a.run:
        R, tc, z, fr = a.run
        run(R, tc * 1e-3 if tc > 0.1 else tc, z, fr, a.load, a.T, a.vx0, a.dtfac, a.L,
            a.dxfac, not a.nodrag, a.nameT)
    if a.lyap:
        R, tc, z, fr = a.lyap
        lyap(R, tc * 1e-3 if tc > 0.1 else tc, z, fr, a.load, a.tpre, a.ttwin,
             n_starts=a.nstarts, dtfac=a.dtfac, vx0=a.vx0)
