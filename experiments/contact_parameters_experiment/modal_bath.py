"""
B3 CONTROL: the same linear Hamiltonian bath + free-bouncing droplet as HQA.py,
written once for two geometries that differ ONLY in dimension:

  kind="line"  1D bath (x), periodic box of length L, droplet at x = 0
               -> cosine modes k_n = 2 pi n / L, weight W_n = L/2 (L for n=0)
               droplet = cylinder per unit length, m = rho_d pi R^2
  kind="axi"   2D bath (r, theta), axisymmetric, disk of radius a with a wall
               (phi_r = 0 at r = a), droplet at r = 0
               -> Fourier-Bessel modes J0(k_j r), k_j = j'_{0,j}/a (zeros of
               J1, incl. k = 0), weight W_j = pi a^2 J0(k_j a)^2
               droplet = sphere, m = rho_d (4/3) pi R^3

Equations (identical to HQA.WaveSimulation, in modal form; every operator of
HQA is diagonal in these bases):

    eta_t = D(k) phi - 2 nu k^2 eta,            D(k) = |k| tanh(|k| H)
    phi_t = -g(t) eta - (sigma/rho) k^2 eta - 2 nu k^2 phi - P/rho
    g(t)  = g0 (1 + Gamma sin(Omega t))         (bath frame; drop feels it too)

Footprint: the same Gaussian in both dimensions, G_s = exp(-|x|^2/2s^2)/norm,
whose Fourier symbol is ghat(k) = exp(-s^2 k^2/2) in 1D AND 2D.  With
eta = sum_j eta_j psi_j:

    read   e  = <G_s, eta>      = sum_j ghat_j eta_j
    spread P_j = F ghat_j / W_j                      (exact discrete adjoints)

so the whole droplet/bath coupling differs between 1D and 2D only through the
modal density 1/W_j (W ~ L/2 in 1D, W ~ 2a/k for large ka in 2D: the extra
factor k is the 2D radiation/geometric spreading).

Contact (HQA ContactModel, mode "real", force_law "linear"):
    delta = e - (y - R);  if delta > 0:  F = max(k delta + c (e_dot - v_y), 0)
    k = mu (pi/t_c)^2, c = 2 zeta mu pi / t_c,  mu = m m_a/(m + m_a),
    m_a = rho / <G_s, D G_s> = rho / sum_j ghat_j^2 D_j / W_j
Air drag: Stokes, 6 pi mu_air R (sphere) / 3 pi mu_air (cylinder per length,
HQA.stokes_drag_per_length).  No horizontal motion (symmetric).

Time stepping: exactly the HQA/damped_bounce.integrate Stormer-Verlet order
(kick wave, kick drop, drift wave, drift drop, update force, kick, kick), with
the viscous terms evaluated as in HQA (kick: pre-kick phi; drift: pre-drift
eta; e_dot from the post-drift eta).  Implemented in numba.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                   # noqa: E402
from numba import njit                                               # noqa: E402
from scipy.special import jn_zeros, j0                               # noqa: E402

FL = dict(R=0.035, rho_d=0.949, rho=0.949, sigma=20.6, nu=0.16)    # silicone
G0 = 981.0
F_DRIVE = 80.0
OMEGA = 2 * np.pi * F_DRIVE
H_DEPTH = 0.5            # deep (k_F H = 6.6); same as the parallel flat-1D sweep
DT = 3.125e-5            # HQA/damped_bounce step: 400 steps per drive period
H0 = 0.05                # release height of the drop bottom above z = 0
MU_AIR = 1.81e-4
S_1D = 1.5 * 0.03125     # the 1D baseline footprint max(R, 1.5 dx) = 0.0469


# ---------------------------------------------------------------- geometry
class ModalBath:
    def __init__(self, kind, size, kmax=150.0, H=H_DEPTH, s=FL["R"],
                 fl=FL, ghat=None, k=None, W=None):
        self.kind, self.size, self.H, self.s, self.fl = kind, size, H, s, fl
        if k is not None:                       # explicit modes (validation)
            self.k, self.W = np.asarray(k, float), np.asarray(W, float)
        elif kind == "line":
            L = size
            n = np.arange(0, int(np.floor(kmax * L / (2 * np.pi))) + 1)
            self.k = 2 * np.pi * n / L
            self.W = np.full(n.size, L / 2.0)
            self.W[0] = L
        elif kind == "axi":
            a = size
            nz = int(np.ceil(kmax * a / np.pi)) + 5
            z = np.concatenate([[0.0], jn_zeros(1, nz)])
            z = z[z <= kmax * a]
            self.k = z / a
            self.W = np.pi * a ** 2 * j0(z) ** 2
        else:
            raise ValueError(kind)
        self.ghat = np.exp(-0.5 * (s * self.k) ** 2) if ghat is None else np.asarray(ghat, float)
        self.D = self.k * np.tanh(self.k * H)
        self.Gc = self.ghat / self.W            # pressure coefficient per unit F
        rho, R, rd = fl["rho"], fl["R"], fl["rho_d"]
        self.m = rd * (4.0 / 3.0) * np.pi * R ** 3 if kind == "axi" else rd * np.pi * R ** 2
        self.ma = rho / float(np.sum(self.ghat ** 2 * self.D / self.W))
        self.mu = self.m * self.ma / (self.m + self.ma)
        self.drag = 6 * np.pi * MU_AIR * R if kind == "axi" else 3 * np.pi * MU_AIR
        # static stiffness of the read surface (k = 0 mode frozen), nu = 0
        kk = self.k[1:]
        self.ks = 1.0 / float(np.sum(self.ghat[1:] ** 2 / self.W[1:]
                                     / (rho * G0 + fl["sigma"] * kk ** 2)))

    def contact(self, t_c, zeta):
        w0 = np.pi / t_c
        return self.mu * w0 ** 2, 2.0 * zeta * self.mu * w0

    def field(self, coef, x):
        """Physical field at x (1D) or r (axi) from modal coefficients."""
        x = np.asarray(x, float)
        if self.kind == "line":
            return np.cos(np.outer(x, self.k)) @ coef
        return j0(np.outer(x, self.k)) @ coef

    def describe(self):
        return (f"{self.kind} size={self.size} modes={self.k.size} kmax={self.k[-1]:.1f} "
                f"s={self.s:.4f} m={self.m:.4e} m_a={self.ma:.4e} m_a/m={self.ma/self.m:.3f} "
                f"k_s={self.ks:.4g} drag={self.drag:.3e}")


# ---------------------------------------------------------------- integrator
@njit(cache=True)
def _integrate(k2s, D, nu2k2, ghat, Gc, eta, phi, state, m, kspr, cdash, drag,
               R, rho, g0, Gam, Om, dt, t0, nsteps, save_every,
               out_t, out_y, out_e, out_vy, out_F, contact, Fext, energy_out, W,
               law, lawp):
    """state = [y, vy, F]; Fext >= 0 means a prescribed force (no drop).
    law 0: linear spring + clipped dashpot (HQA).  law 1: Molacek-Bush log
    spring, lawp = [c1, c2, c3, mu_visc] (see mb_force)."""
    y, vy, F = state[0], state[1], state[2]
    n = eta.size
    h = 0.5 * dt
    js = 0
    delta = 0.0
    for i in range(nsteps):
        t = t0 + i * dt
        g = g0 * (1.0 + Gam * np.sin(Om * t))
        for j in range(n):
            phi[j] += h * (-(g + k2s[j]) * eta[j] - nu2k2[j] * phi[j] - F * Gc[j] / rho)
        vy += h * (-g + F / m - drag * vy / m)
        e = 0.0
        ed = 0.0
        for j in range(n):
            pz = D[j] * phi[j]
            eta[j] += dt * (pz - nu2k2[j] * eta[j])
            e += ghat[j] * eta[j]
            ed += ghat[j] * (pz - nu2k2[j] * eta[j])
        y += dt * vy
        t1 = t + dt
        if Fext[0] >= 0.0:
            ramp = min(t1 / Fext[1], 1.0)
            F = Fext[0] * (3 * ramp ** 2 - 2 * ramp ** 3)
            con = False
        else:
            delta = e - (y - R)
            if delta > 0.0:
                if law == 0:
                    F = kspr * delta + cdash * (ed - vy)
                else:
                    gg = g0 * (1.0 + Gam * np.sin(Om * t1))
                    Lg = np.log(lawp[0] * R / delta)
                    if Lg < 1.0:
                        Lg = 1.0
                    a3 = lawp[2] / Lg ** 2
                    F = (m * gg * a3 + (4.0 / 3.0) * np.pi * lawp[3] * R * lawp[1] / Lg * (ed - vy)
                         + 2.0 * np.pi * lawp[4] * delta / Lg) / (1.0 + a3)
                if F < 0.0:
                    F = 0.0
                con = True
            else:
                F = 0.0
                con = False
        contact[i] = con
        g1 = g0 * (1.0 + Gam * np.sin(Om * t1))
        for j in range(n):
            phi[j] += h * (-(g1 + k2s[j]) * eta[j] - nu2k2[j] * phi[j] - F * Gc[j] / rho)
        vy += h * (-g1 + F / m - drag * vy / m)
        if i % save_every == 0:
            out_t[js] = t1
            out_y[js] = y
            out_e[js] = e
            out_vy[js] = vy
            out_F[js] = F
            if energy_out.size > 1:
                ew = 0.0
                for j in range(n):
                    ew += 0.5 * rho * W[j] * (D[j] * phi[j] ** 2 + (g1 + k2s[j]) * eta[j] ** 2)
                ed_ = 0.5 * m * vy ** 2 + m * g1 * y
                if con and delta > 0.0:
                    ed_ += 0.5 * kspr * delta ** 2
                energy_out[js] = ew + ed_
            js += 1
        if not np.isfinite(y):
            break
    state[0], state[1], state[2] = y, vy, F
    return js


def simulate(bath, Gamma, t_c, zeta, T, nu=None, y0=None, vy0=0.0,
             save_every=10, Fext=None, energy=False, eta0=None, phi0=None,
             dt=DT, drag=None, law=0, lawp=None):
    fl = bath.fl
    nu = fl["nu"] if nu is None else nu
    R = fl["R"]
    kspr, cdash = bath.contact(t_c, zeta)
    k2s = fl["sigma"] / fl["rho"] * bath.k ** 2
    nu2k2 = 2 * nu * bath.k ** 2
    eta = np.zeros_like(bath.k) if eta0 is None else eta0.copy()
    phi = np.zeros_like(bath.k) if phi0 is None else phi0.copy()
    state = np.array([R + H0 if y0 is None else y0, vy0, 0.0])
    n = int(round(T / dt))
    nrec = n // save_every + 1
    out = {q: np.full(nrec, np.nan) for q in ("t", "y", "e", "vy", "F")}
    contact = np.zeros(n, np.bool_)
    fx = np.array([-1.0, 1.0]) if Fext is None else np.asarray(Fext, float)
    en = np.full(nrec, np.nan) if energy else np.zeros(1)
    js = _integrate(k2s, bath.D, nu2k2, bath.ghat, bath.Gc, eta, phi, state,
                    bath.m, kspr, cdash, bath.drag if drag is None else drag, R, fl["rho"], G0, Gamma, OMEGA,
                    dt, 0.0, n, save_every, out["t"], out["y"], out["e"],
                    out["vy"], out["F"], contact, fx, en, bath.W, law,
                    np.zeros(5) if lawp is None else np.asarray(lawp, float))
    res = {q: v[:js] for q, v in out.items()}
    res["tc"] = dt * np.arange(1, n + 1)
    res["contact"] = contact
    res["eta"], res["phi"], res["state"] = eta, phi, state
    res["k"], res["c"] = kspr, cdash
    if energy:
        res["energy"] = en[:js]
    return res


def mb_lawp(fl=FL, nu_true=0.20, c1=2.0, c2=12.5, c3=1.4):
    """Molacek & Bush (2013, JFM 727, 582) log-spring constants for 20 cSt
    (c2 = 12.5), as quoted by Wind-Willassen et al. (2013) eq. (2):
      -m g* = (1 + c3/ln^2|c1 R/Z|) m z'' + 4/3 pi mu R c2/ln|c1 R/Z| Z' + 2 pi sigma Z/ln|c1 R/Z|
    with Z = -delta measured from the RESOLVED surface (so the bath compliance
    is counted twice -- a sensitivity arm only).  The contact force is
      F = (m g* a3 + D(e' - v) + K delta)/(1 + a3),  a3 = c3/ln^2."""
    return [c1, c2, c3, fl["rho"] * nu_true, fl["sigma"]]


# ---------------------------------------------------------------- Floquet
def floquet_threshold(k, H=H_DEPTH, fl=FL, dt=DT, nu=None, lo=0.5, hi=12.0,
                      iters=40):
    """Per-mode Faraday threshold of the DISCRETE Stormer-Verlet scheme:
    smallest Gamma at which the one-drive-period monodromy matrix of mode k has
    a multiplier of modulus > 1.  Vectorised over k."""
    nu = fl["nu"] if nu is None else nu
    k = np.atleast_1d(np.asarray(k, float))
    Dk = k * np.tanh(k * H)
    k2s = fl["sigma"] / fl["rho"] * k ** 2
    v = 2 * nu * k ** 2
    nper = int(round(1.0 / (F_DRIVE * dt)))
    h = 0.5 * dt

    def maxmult(Gam):
        # M = product of step matrices acting on (eta, phi)
        a, b, c, d = np.ones_like(k), np.zeros_like(k), np.zeros_like(k), np.ones_like(k)
        for i in range(nper):
            t = i * dt
            for (tt, kind) in ((t, "K"), (None, "D"), (t + dt, "K")):
                if kind == "K":
                    g = G0 * (1 + Gam * np.sin(OMEGA * tt))
                    # phi' = -h(g+k2s) eta + (1-h v) phi
                    p, q = -h * (g + k2s), 1 - h * v
                    a, b, c, d = a, b, p * a + q * c, p * b + q * d
                else:
                    # eta' = (1-dt v) eta + dt D phi
                    p, q = 1 - dt * v, dt * Dk
                    a, b = p * a + q * c, p * b + q * d
        tr, det = a + d, a * d - b * c
        disc = np.sqrt((tr ** 2 - 4 * det).astype(complex))
        return np.maximum(np.abs((tr + disc) / 2), np.abs((tr - disc) / 2))

    lo_a, hi_a = np.full(k.size, lo), np.full(k.size, hi)
    for _ in range(iters):
        mid = 0.5 * (lo_a + hi_a)
        unst = maxmult(mid) > 1.0
        hi_a = np.where(unst, mid, hi_a)
        lo_a = np.where(unst, lo_a, mid)
    return 0.5 * (lo_a + hi_a)


def faraday_k(fl=FL, H=H_DEPTH):
    from scipy.optimize import brentq
    w2 = (OMEGA / 2) ** 2
    return brentq(lambda k: (G0 * k + fl["sigma"] / fl["rho"] * k ** 3)
                  * np.tanh(k * H) - w2, 1.0, 50.0)


def domain_gamma_F(bath, band=(8.0, 20.0)):
    """Gamma_F of the discrete domain: min of the per-mode thresholds."""
    sel = (bath.k > band[0]) & (bath.k < band[1])
    gk = floquet_threshold(bath.k[sel])
    j = np.argmin(gk)
    return float(gk[j]), float(bath.k[sel][j])
