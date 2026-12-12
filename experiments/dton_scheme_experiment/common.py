"""
Shared harness for the DtoN-scheme comparison: one builder, one step, one
recorder, used by every measurement script in this folder.

WHY THIS FILE EXISTS
--------------------
The question is narrow: on the mapped (variable-bottom) pool, does it matter
whether the Dirichlet-to-Neumann operator is discretised as

    "nachbin"   D = A2^T (1/M) S A1^T E      (Nachbin, Milewski & Bush,
                                             Phys. Rev. Fluids 2, 034801, 2017)
    "galerkin"  D = (dxi/dx) P^T S P,  P = A1^T E

The first is matrix-free and built from two independent spline interpolants,
so it is not self-adjoint; the second is a Galerkin projection of the exact
(conformally invariant) Dirichlet energy, so it is symmetric positive
semidefinite by construction.  If the comparison is to say anything about the
OPERATOR, nothing else may differ between the two runs.  Three things would
otherwise differ silently, and this file pins all three:

  1. The contact spring k.  `k = mu (pi/t_c)^2` uses the reduced mass, and the
     added mass m_a = rho / <G, D G> is read through the operator -- so it
     differs by ~1% between schemes.  k is therefore fixed ONCE from the
     galerkin m_a (evaluated at x = 0, the convention `DropSystem.bind` uses)
     and handed to both schemes.  `DropSystem.added_mass` is still set by bind
     from each scheme's own operator, but it is only used for diagnostics.

  2. The integrator.  `step` below is the exact loop of
     `experiments/dton_scheme_experiment/two_droplets.py` (kick 1/2 -> drift ->
     update_forces -> kick 1/2 -> manage_ghost), with the step size exposed so
     dt can be halved.

  3. The start.  `build` takes position, velocity and release height
     explicitly, unlike `two_droplets.build`, which reads a module global for
     the position and hard-codes vx = 0.

Pools are built once per (process, scheme) and cached, because the galerkin
operator costs ~0.3 s to assemble and the matrices ~4 MB each to load.

Nothing here touches HQA.py or the sibling experiment folders; they are
imported through the path bootstrap below.  `geometry.py` is a copy of the
two-droplet study's, so this folder runs on its own.
"""
import os
import sys

# A 256 x 256 matvec is slower multithreaded than not (0.12 vs 0.29 ms a step
# measured here), and the scripts run several cases in parallel processes.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                       # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           os.path.join(_ROOT, "experiments", "ghost_method_experiment"),
           os.path.join(_ROOT, "experiments", "force_law_experiment"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from HQA import (PhysicalParams, InitialConditions, WaveSimulation,   # noqa: E402
                    DropSystem, ContactModel, PressureKernel,
                    stokes_drag_per_length, second_derivative)
from geometry import (build_pool, cavity_centres, X, L, N, DX, DT,      # noqa: E402
                      MIRROR, REGIONS)
from conservation import fluid_momentum                                  # noqa: E402

SCHEMES = ("galerkin", "nachbin")

# Droplet and fluid constants: the two-droplet study's, unchanged.
R_DROP, RHO_DROP = 0.05, 0.95
M_DROP = RHO_DROP * np.pi * R_DROP ** 2
S_KERNEL = max(R_DROP, 1.5 * DX)
T_CONTACT = 3e-3
H0 = 0.05                             # release height above the undisturbed surface
SIGMA, NU, F_DRIVE = 70.0, 0.2, 80.0
G0 = 981.0
E_RELEASE = M_DROP * G0 * H0          # energy a droplet released from H0 can exchange

K_REFERENCE = "galerkin"              # the scheme whose m_a fixes the spring k

_POOLS = {}


# ================================================================== geometry

def get_pool(scheme):
    """(pool, recovered depth) for `scheme`, built once per process."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    if scheme not in _POOLS:
        _POOLS[scheme] = build_pool(scheme=scheme)
    return _POOLS[scheme]


def right_cavity_centre():
    """The deepest node of the right side cavity, x = +1.4375."""
    return cavity_centres(get_pool("galerkin")[1])[1]


def added_mass(scheme):
    """m_a = rho / <G, D G> for the droplet kernel at x = 0, through `scheme`."""
    pool, _ = get_pool(scheme)
    return PressureKernel(X, L, DX, S_KERNEL).added_mass(pool, 1.0)


def spring_constant():
    """The ONE contact spring both schemes use (see module docstring, point 1)."""
    ma = added_mass(K_REFERENCE)
    mu = M_DROP * ma / (M_DROP + ma)
    return mu * (np.pi / T_CONTACT) ** 2


def dense_operator(scheme):
    """
    The mapped DtoN as a dense (N, N) matrix.

    galerkin: the cached matrix the solver itself uses.
    nachbin : assembled column by column, by applying the matrix-free chain to
              unit vectors.  This is the operator the solver applies, exactly.
    """
    pool, _ = get_pool(scheme)
    if scheme == "galerkin":
        pool.dton(np.zeros(N))                  # forces the lazy build
        return pool._D_map.copy()
    eye = np.eye(N)
    return np.column_stack([pool.dton(eye[:, j]) for j in range(N)])


def mirror_matrix():
    """R, the exact index reflection x_i -> -x_i as a permutation matrix."""
    R = np.zeros((N, N))
    R[np.arange(N), MIRROR] = 1.0
    return R


# =================================================================== builder

def build(scheme, gamma=0.0, x0=None, vx0=0.0, h0=H0, nu=NU, drag=True,
          eta0=None, phi0=None, k=None):
    """
    One droplet (or none, if x0 is None) on the mapped pool.

    mode="real" and c=0, as everywhere else in the repo.  `k` defaults to the
    shared spring_constant(); pass it explicitly only to test that choice.
    """
    pool, _ = get_pool(scheme)
    phys = PhysicalParams(sigma=SIGMA, rho=1.0, nu=nu, g0=G0,
                          gamma=gamma, Omega=2 * np.pi * F_DRIVE)
    model = ContactModel(k=spring_constant() if k is None else k, c=0.0,
                         mode="real", kernel_sigma=S_KERNEL,
                         air_drag=stokes_drag_per_length(R_DROP) if drag else 0.0)
    wave = WaveSimulation(
        pool=pool, physical=phys, N=N,
        init=InitialConditions(np.zeros(N) if eta0 is None else eta0.copy(),
                               np.zeros(N) if phi0 is None else phi0.copy()))
    drops = DropSystem(model=model)
    if x0 is not None:
        drops.add_drop(x0, R_DROP + h0, vx0, 0.0, radius=R_DROP, density=RHO_DROP)
        drops.bind(wave)
    drops.update_forces(wave)
    return wave, drops


def step(wave, drops, dt):
    """One step: the two-droplet study's integrator, verbatim."""
    g = wave.g_of_t()
    wave.kick(dt / 2, drops.pressure)
    drops.kick(dt / 2, g)
    wave.drift(dt)
    drops.drift(dt)
    drops.update_forces(wave)
    g1 = wave.g_of_t()
    wave.kick(dt / 2, drops.pressure)
    drops.kick(dt / 2, g1)
    drops.manage_ghost(wave)            # no-op in "real"


# ================================================================ diagnostics

def wave_energy(wave):
    """
    The bath energy the discrete dynamics actually conserves.

        E = 1/2 rho dx phi.D phi + 1/2 rho g dx eta.eta - 1/2 sigma dx eta.eta_xx

    It differs from `WaveSimulation.energy()` in ONE place: the surface-tension
    term.  The repo writes it as +1/2 sigma int eta_x^2 with eta_x from
    `spectral_derivative`, which ZEROES the Nyquist mode; the kick uses
    `second_derivative`, which keeps it at -k_N^2.  The two agree on any field
    with no Nyquist content -- every field a flat pool produces, since the
    flat DtoN is diagonal in Fourier -- but a mapped operator is not, and
    galerkin couples a little energy into k_N (|eta_hat_N| ~ 6e-4 here).  The
    repo functional then misses sigma k_N^2 |eta_hat_N|^2 / 2 and shows a
    dt-INDEPENDENT drift floor of 4.4e-4 in E1 that is not the integrator's.
    Both are recorded; the -eta.eta_xx form is the one the scheme conserves.
    """
    p = wave.physical
    ke = 0.5 * p.rho * wave.dx * float(wave.phi @ wave.pool.dton(wave.phi))
    pe_g = 0.5 * p.rho * wave.g_of_t() * wave.dx * float(wave.eta @ wave.eta)
    pe_s = -0.5 * p.sigma * wave.dx * float(
        wave.eta @ second_derivative(wave.eta, wave.pool.L))
    return ke + pe_g + pe_s


def total_energy(wave, drops):
    """Bath (consistent form, see wave_energy) + droplet + contact spring."""
    return wave_energy(wave) + drops.energy(wave.g_of_t())["total"]


def total_energy_repo(wave, drops):
    """The same total with the repo's `WaveSimulation.energy()`."""
    return wave.energy()["total"] + drops.energy(wave.g_of_t())["total"]


def fluid_mass(wave):
    """integral eta dx.  Conserved iff 1^T D = 0, i.e. the operator's columns
    sum to zero -- a property of the scheme, not of the integrator."""
    return DX * float(wave.eta.sum())


def total_momentum(wave, drops):
    """Recorded DESCRIPTIVELY only: the variable bottom breaks translation
    invariance, so momentum is not conserved by either scheme."""
    return fluid_momentum(wave) + sum(d.mass * d.vx for d in drops.drops)


def integrate(wave, drops, T, dt, every, progress=None, label=""):
    """
    Integrate for time T at step dt.

    Recorded every `every` steps (energy is the expensive one under nachbin,
    ~0.25 ms a call): t, E (consistent form), E_repo, mass, P, eta_max.
    Recorded EVERY step, because they are cheap and impacts are short:
    droplet x, vx, y, vy and the contact flag.

    Returns a dict of arrays plus `blew_up` (time, or nan).
    """
    n = int(round(T / dt))
    nd = len(drops.drops)
    nrec = n // every + 1
    rec = {k: np.full(nrec, np.nan)
           for k in ("t", "E", "E_repo", "mass", "P", "eta_max")}
    path = {k: np.full(n + 1, np.nan) for k in ("x", "vx", "y", "vy")}
    path["contact"] = np.zeros(n + 1, bool)
    path["tt"] = dt * np.arange(n + 1)

    def sample(j):
        rec["t"][j] = wave.t
        rec["E"][j] = total_energy(wave, drops)
        rec["E_repo"][j] = total_energy_repo(wave, drops)
        rec["mass"][j] = fluid_mass(wave)
        rec["P"][j] = total_momentum(wave, drops)
        rec["eta_max"][j] = float(np.abs(wave.eta).max())

    def track(i):
        if nd:
            d = drops.drops[0]
            path["x"][i], path["vx"][i] = d.x, d.vx
            path["y"][i], path["vy"][i] = d.y, d.vy
            path["contact"][i] = d.contact

    sample(0)
    track(0)
    j, blew = 1, np.nan
    for i in range(1, n + 1):
        step(wave, drops, dt)
        track(i)
        if i % every == 0:
            if not np.isfinite(wave.eta).all():
                blew = wave.t
                print(f"    [{label}] BLEW UP at t = {blew:.4f} s", flush=True)
                break
            sample(j)
            j += 1
        if progress and i % progress == 0:
            x = drops.drops[0].x if nd else np.nan
            print(f"    [{label}] t = {wave.t:6.3f} s  x = {x:+.6f}  "
                  f"eta_max = {np.abs(wave.eta).max():.3e}", flush=True)
    out = {k: v[:j] for k, v in rec.items()}
    out.update(path)
    out["blew_up"] = blew
    return out


def energy_drift(E, scale):
    """max_t |E(t) - E(0)| / scale, ignoring nan tails after a blow-up."""
    E = E[np.isfinite(E)]
    return float(np.abs(E - E[0]).max() / scale)


def unwrap_x(x):
    """The droplet x is wrapped into [-L/2, L/2) each step; undo that."""
    return np.unwrap(x, period=L)
