"""
Semi-analytic walking theory for the LINEAR pilot-wave model of HQA.py on a
FLAT bath, in 1D (line load on a 1D surface) and 2D (point load on a 2D
surface) -- same per-mode equations in both, only the Fourier measure differs.

Per Fourier mode k (HQA.WaveSimulation, flat pool, exactly):

    eta_t = D(k) phi - 2 nu k^2 eta                       D = k tanh(kH)
    phi_t = -(g(t) + sigma k^2/rho) eta - 2 nu k^2 phi - P_hat/rho
    g(t)  = g0 (1 + Gam sin(Om t))

Droplet at X(t) = u t (steady walking at constant u; u = 0 is the bouncer):
    P(x,t) = q(t) gp(x - X),     slope read S(t) = int gr(x - X) eta_x dx

In the co-moving variable z(k,t) = e^{i kx X} [eta_hat, phi_hat] every mode
obeys   z' = (A(t) + i kx u) z + [0, -q(t) gp_hat(k)/rho],  A T-periodic,
and q is 2T-periodic (one impact per Faraday period T_F = 2T).  The steady
state is the unique 2T-periodic solution (exists for Gam < Gam_F):

    z(0) = (I - Phi~(2T,0))^{-1} z_p(2T)

(z_p: forced solution from z = 0; Phi~: homogeneous propagator incl. i kx u).
Then
    1D: S(t) = -(1/pi)        int_0^inf k   gr gp-normalised Im z_eta dk
    2D: S(t) = -(1/(4 pi^2))  int_0^inf k^2 gr dk int_0^{2pi} cos(th) Im z_eta dth
and the mean wave force on the drop is   Fw(u) = -<Fh(t) S(t)>_{2T}.
Steady walking:  (c <Fh> + D_air) u = Fw(u).  Threshold: Fw'(0) = c<Fh> + D_air.
Nothing here is asymptotic except the constant-u (no intra-bounce velocity
modulation) assumption; the asymptotic Floquet kernel is in `floquet_*`.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                       # noqa: E402
from scipy.special import j1                                             # noqa: E402

SIG, RHO, NU, G0, H = 20.6, 0.949, 0.16, 981.0, 0.5
FD = 80.0
OM = 2 * np.pi * FD
T = 1.0 / FD            # drive period
TF = 2 * T              # Faraday (bounce) period
GAMMA_F = 4.2006        # exact Floquet, robustness/floquet_gf.py (continuum 4.20053)
R = 0.035
LAMBDA_F = 0.475


def omega0(k):
    return np.sqrt((G0 * k + SIG / RHO * k ** 3) * np.tanh(k * H))


def kF_value():
    from scipy.optimize import brentq
    return brentq(lambda k: omega0(k) - OM / 2, 5, 30)


KF = kF_value()          # inviscid omega0(k) = Om/2: 13.224 /cm
KC = 12.5445             # most unstable k of the viscous Floquet problem (Gam_F = 4.20035)
GAMMA_F_CONT = 4.20035


# ----------------------------------------------------------------- footprints
def g_gauss(k, s):
    return np.exp(-0.5 * (s * k) ** 2)


def g_tophat1d(k, a):
    return np.sinc(k * a / np.pi)                 # sin(ka)/(ka)


def g_disc2d(k, a):
    x = np.where(k * a == 0, 1e-30, k * a)
    return 2 * j1(x) / x


# ----------------------------------------------------------------- k grids
def kgrid(kmax=150.0, kmin=0.2, n_core=1200, n_out=700, half=3.0):
    """Nonuniform grid, dense around k_F; returns nodes and trapezoid weights."""
    kc = 0.5 * (KC + KF)
    a = np.linspace(kmin, kc - half, n_out // 2, endpoint=False)
    b = np.linspace(kc - half, kc + half, n_core, endpoint=False)
    c = np.geomspace(kc + half, kmax, n_out // 2)
    k = np.concatenate([a, b, c])
    w = np.zeros_like(k)
    dk = np.diff(k)
    w[:-1] += dk / 2
    w[1:] += dk / 2
    return k, w


# ----------------------------------------------------------------- forcing
def halfsine(phi_on, tc, mean=1.0):
    """2T-periodic half-sine pulse starting at drive phase phi_on (rad, g =
    g0(1+Gam sin Om t) convention), duration tc, time-mean `mean` over 2T."""
    t_on = (phi_on / OM) % TF
    amp = mean * TF * np.pi / (2 * tc)            # int amp sin(pi s/tc) ds = amp 2tc/pi

    def q(t):
        s = (np.asarray(t) - t_on) % TF
        return np.where(s < tc, amp * np.sin(np.pi * np.clip(s, 0, tc) / tc), 0.0)
    return q


def sampled(tt, ff):
    """2T-periodic interpolant of a sampled profile on [0, 2T)."""
    tt = np.asarray(tt)
    ff = np.asarray(ff)
    t_ext = np.concatenate([tt - TF, tt, tt + TF])
    f_ext = np.concatenate([ff, ff, ff])

    def q(t):
        return np.interp(np.asarray(t) % TF, t_ext, f_ext)
    return q


# ----------------------------------------------------------------- core solver
class Modes:
    """Vectorised RK4 for the per-mode system over one Faraday period."""

    def __init__(self, k, kx, gp, gam, nT=400):
        self.k = k                      # shape (...)
        self.kx = kx                    # same shape: k (1D) or k cos(th) (2D)
        self.gp = gp
        self.D = k * np.tanh(k * H)
        self.a = 2 * NU * k ** 2
        self.s2 = SIG / RHO * k ** 2
        self.gam = gam
        self.nT = nT
        self.dt = T / nT

    def rhs(self, t, e, p, iku, qt):
        g = G0 * (1 + self.gam * np.sin(OM * t))
        de = self.D * p - self.a * e + iku * e
        dp = -(g + self.s2) * e - self.a * p + iku * p - qt * self.gp / RHO
        return de, dp

    def integrate(self, e, p, u, q, t0=0.0, n=None, observe=None):
        dt = self.dt
        n = 2 * self.nT if n is None else n
        iku = 1j * self.kx * u
        t = t0
        for i in range(n):
            q0 = 0.0 if q is None else float(q(t))
            qh = 0.0 if q is None else float(q(t + dt / 2))
            q1 = 0.0 if q is None else float(q(t + dt))
            k1e, k1p = self.rhs(t, e, p, iku, q0)
            k2e, k2p = self.rhs(t + dt / 2, e + dt / 2 * k1e, p + dt / 2 * k1p, iku, qh)
            k3e, k3p = self.rhs(t + dt / 2, e + dt / 2 * k2e, p + dt / 2 * k2p, iku, qh)
            k4e, k4p = self.rhs(t + dt, e + dt * k3e, p + dt * k3p, iku, q1)
            e = e + dt / 6 * (k1e + 2 * k2e + 2 * k3e + k4e)
            p = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
            t = t + dt
            if observe is not None:
                observe(i + 1, t, e, p)
        return e, p

    def periodic_state(self, u, q):
        """Initial state of the 2T-periodic forced solution."""
        sh = self.k.shape
        z = np.zeros(sh, complex)
        o = np.ones(sh, complex)
        ep, pp = self.integrate(z, z, u, q)
        e1, p1 = self.integrate(o, z, u, None)
        e2, p2 = self.integrate(z, o, u, None)
        # (I - Phi) z0 = zp,  Phi = [[e1, e2], [p1, p2]]
        a11, a12, a21, a22 = 1 - e1, -e2, -p1, 1 - p2
        det = a11 * a22 - a12 * a21
        e0 = (a22 * ep - a12 * pp) / det
        p0 = (-a21 * ep + a11 * pp) / det
        return e0, p0


def slope_series(u, q, gam, dim=1, k=None, wk=None, gp=None, gr=None,
                 ntheta=32, nT=400, box=None):
    """S(t) on [0, 2T] for the steady periodic state at speed u.
    1D continuum (k, wk) or box sum (box = L: k_n = 2 pi n / L).
    Returns t (2nT+1,), S (2nT+1,)."""
    if dim == 1:
        kk, ww = k, wk
        kx = kk
        if box is not None:
            weight = -(2.0 / box) * kk * gr          # (1/pi) * (2 pi/L) sum
        else:
            weight = -(1 / np.pi) * ww * kk * gr
        G = gp
    else:
        th, wth = np.polynomial.legendre.leggauss(ntheta)
        th = (th + 1) * np.pi / 4                    # [0, pi/2]
        wth = wth * np.pi / 4
        kk = k[:, None] * np.ones_like(th)[None, :]
        kx = k[:, None] * np.cos(th)[None, :]
        weight = (-(1 / (4 * np.pi ** 2)) * (wk * k ** 2 * gr)[:, None]
                  * (4 * wth * np.cos(th))[None, :])
        G = gp[:, None] * np.ones_like(th)[None, :]
    M = Modes(kk, kx, G, gam, nT)
    e0, p0 = M.periodic_state(u, q)
    n = 2 * nT
    S = np.zeros(n + 1)
    S[0] = float(np.sum(weight * e0.imag))

    def obs(i, t, e, p):
        S[i] = float(np.sum(weight * e.imag))
    M.integrate(e0, p0, u, q, observe=obs)
    tt = np.arange(n + 1) * M.dt
    return tt, S


def wave_force(u, q, gam, **kw):
    """Fw(u) = -<q S>_{2T} per unit 'Fh' normalised so that Fh == q.
    Returns Fw (and the series)."""
    tt, S = slope_series(u, q, gam, **kw)
    f = np.asarray(q(tt), float) * S
    Fw = -np.trapz(f, tt) / TF
    return Fw, tt, S


# ----------------------------------------------------------------- Floquet
def monodromy(k, gam, nT=800):
    """One-drive-period monodromy for an array of k: returns (2,2,nk)."""
    M = Modes(k, k * 0, k * 0, gam, nT)
    z = np.zeros(k.shape, complex)
    o = np.ones(k.shape, complex)
    e1, p1 = M.integrate(o, z, 0.0, None, n=nT)
    e2, p2 = M.integrate(z, o, 0.0, None, n=nT)
    return np.array([[e1, e2], [p1, p2]]).real


def floquet_rate(k, gam, nT=800):
    """Largest Floquet exponent sigma(k) = ln|mu_max| / T (1/s) and mu."""
    Mm = monodromy(k, gam, nT)
    tr = Mm[0, 0] + Mm[1, 1]
    det = Mm[0, 0] * Mm[1, 1] - Mm[0, 1] * Mm[1, 0]
    disc = np.sqrt((tr / 2) ** 2 - det + 0j)
    mu1 = tr / 2 + disc
    mu2 = tr / 2 - disc
    mu = np.where(np.abs(mu1) >= np.abs(mu2), mu1, mu2)
    return np.log(np.abs(mu)) / T, mu
