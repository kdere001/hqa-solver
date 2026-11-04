import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from scipy.fft import fft, ifft, fftfreq
from dataclasses import dataclass, field
from typing import Callable, Optional, List


# ============================================================
#  ORIGINAL USER VISUALIZATION FUNCTIONS (UNMODIFIED)
# ============================================================

def wave_drawer(eta, X_s, pool_shape_function, draw_radius, ylims, ax=None,
                drops=None, drop_radius=None):
    """`drops` is a list of per-drop state tuples (x, y, vx, vy, contact, ...)."""
    if ax is None:
        ax = plt.gca()
    ax.plot(X_s, eta, color='blue')
    y_bottom = pool_shape_function(X_s)
    ax.plot(X_s, y_bottom, color='black')
    ax.fill_between(X_s, y_bottom, eta, where=(y_bottom < eta),
                    color='lightblue', alpha=0.5)
    if drops:
        for d in drops:
            in_contact = d[4] if len(d) > 4 else False
            ax.add_patch(plt.Circle(
                (d[0], d[1]), drop_radius if drop_radius else 0.04,
                color=('orangered' if in_contact else 'red'), fill=True, zorder=5))
    ax.set_aspect('equal', 'box')
    ax.set_xlim(-draw_radius, draw_radius)
    ax.set_ylim(ylims[0], ylims[1])
    ax.minorticks_on()
    ax.grid(which='major', linestyle='-', linewidth=0.8, color='gray')
    ax.grid(which='minor', linestyle=':', linewidth=0.4, color='lightgray')


def interactive_wave_viewer(surfaces, X_s, pool_shape_function, draw_radius, ylims,
                            drop_states=None, drop_radius=None):
    fig, ax = plt.subplots(figsize=(32, 4))
    idx = 0
    n = len(surfaces)

    def _drops(i):
        return drop_states[i] if drop_states and i < len(drop_states) else None

    wave_drawer(surfaces[0], X_s, pool_shape_function, draw_radius, ylims, ax,
                drops=_drops(0), drop_radius=drop_radius)
    ax.set_title(f"Frame {idx}")

    def on_key(event):
        nonlocal idx
        if event.key == 'right':
            idx = min(idx + 1, n - 1)
        elif event.key == 'left':
            idx = max(idx - 1, 0)
        else:
            return

        ax.clear()
        wave_drawer(surfaces[idx], X_s, pool_shape_function, draw_radius, ylims, ax,
                    drops=_drops(idx), drop_radius=drop_radius)
        ax.set_title(f"Frame {idx}")
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()


def export_wave_animation(
    filename, surfaces, X_s, pool_shape_function, draw_radius, ylims,
    interval=100, dpi=150, drop_states=None, drop_radius=None
):
    fig, ax = plt.subplots(figsize=(20, 6))

    def update(frame):
        ax.clear()
        drops = drop_states[frame] if drop_states and frame < len(drop_states) else None
        wave_drawer(surfaces[frame], X_s, pool_shape_function, draw_radius, ylims, ax,
                    drops=drops, drop_radius=drop_radius)
        ax.set_title(f"Frame {frame}")
        return ax,

    anim = animation.FuncAnimation(
        fig, update, frames=len(surfaces), interval=interval
    )

    if filename.endswith(".mp4"):
        anim.save(filename, writer="ffmpeg", dpi=dpi)
    elif filename.endswith(".gif"):
        anim.save(filename, writer="pillow", dpi=dpi)
    else:
        raise ValueError("Filename must end with .mp4 or .gif")

    print("Saved animation to", filename)


# ============================================================
# SPECTRAL OPERATORS
# ============================================================

def spectral_derivative(eta, L):
    N = len(eta)
    k = 2 * np.pi * fftfreq(N, d= L / N)
    return np.real(ifft(1j * k * fft(eta)))


def second_derivative(eta, L):
    N = len(eta)
    k = 2 * np.pi * fftfreq(N, d= L / N)
    return np.real(ifft(-k**2 * fft(eta)))


def DtoN(phi, H, L):
    N = len(phi)
    k = 2 * np.pi * fftfreq(N, d= L / N)
    kabs = np.abs(k)
    return np.real(ifft(kabs * np.tanh(kabs * H) * fft(phi)))


def NtoD(phi_z, H, L):
    N = len(phi_z)
    k = 2 * np.pi * fftfreq(N, d= L / N)
    F = fft(phi_z)
    out = np.zeros_like(F, dtype=complex)
    mask = (np.abs(k) != 0)
    out[mask] = F[mask] / (np.abs(k[mask]) * np.tanh(np.abs(k[mask]) * H))
    return np.real(ifft(out))


# ============================================================
# DROPLET PRESSURE KERNEL
# ============================================================

@dataclass
class PressureKernel:
    """
    The droplet's footprint on the free surface.

    A single periodic Gaussian of width `s` is used for BOTH directions of the
    coupling: to read the surface under the droplet, and to spread the droplet's
    reaction force back onto the fluid as a pressure.  Using one array for both
    makes `read` and `spread` exact discrete adjoints,

        dx * sum_j spread(w, F)_j * f_j  ==  F * read(w, f)

    which is the hypothesis behind the energy identity in the docs.

    `s` is PHYSICAL, not a smoothing knob.  It sets how much fluid the droplet
    entrains (see `added_mass`), so it should track the droplet radius, with the
    grid only providing a resolution floor.  Holding s fixed under grid
    refinement is what makes the model converge.
    """
    X_s: np.ndarray
    L: float
    dx: float
    s: float

    def weights(self, x_d: float) -> np.ndarray:
        """Normalized periodic Gaussian centred on x_d.  sum(w)*dx == 1 exactly."""
        r = self.X_s - x_d
        r = r - self.L * np.round(r / self.L)      # minimum image
        w = np.exp(-0.5 * (r / self.s) ** 2)
        return w / (w.sum() * self.dx)

    def read(self, w: np.ndarray, f: np.ndarray) -> float:
        """Footprint-average of a grid field under the droplet."""
        return self.dx * float(w @ f)

    def spread(self, w: np.ndarray, F: float) -> np.ndarray:
        """Turn a force per unit transverse length into a pressure field."""
        return F * w

    def added_mass(self, pool: "Pool", rho: float) -> float:
        """
        Fluid inertia (per unit transverse length) seen through this kernel.

        Linearizing the response to P = F*w:  phi_t = -P/rho  and
        d2(read eta)/dt2 = -(F/rho)*dx*(w . DtoN(w)),  so the kernel behaves as
        a mass

            m_a = rho / ( dx * (w . DtoN(w)) )

        In deep water this tends to the closed form  m_a -> 2*pi*rho*s^2.

        The droplet therefore does NOT oscillate at sqrt(k/m): the contact
        oscillator runs on the REDUCED mass  mu = m*m_a/(m + m_a),  giving a
        contact time  t_c = pi*sqrt(mu/k).
        """
        w = self.weights(0.0)
        return rho / (self.dx * float(w @ pool.dton(w)))


# ============================================================
# PARAMETERS AND GEOMETRY
# ============================================================

@dataclass
class PhysicalParams:
    sigma: float
    rho: float
    nu: float
    g0: float
    gamma: float
    Omega: float


@dataclass
class ComputationalParams:
    N: int
    T: float
    save_every: int = 20
    dt_factor: float = 1e-3

@dataclass
class ConversionMatrices:
    M: Optional[np.ndarray] = None
    A1: Optional[np.ndarray] = None
    A2: Optional[np.ndarray] = None
    x_can: Optional[np.ndarray] = None
    H_can: float = 1.0  # canonical depth (or same as H for flat case)
    # How the mapped DtoN is discretised.  Chosen ONCE, when the mapping is
    # attached; the operator is then built once and reused.
    #   "galerkin"  D = (dxi/dx) P^T S P, P the single physical->canonical
    #               transfer.  Symmetric and positive semidefinite by
    #               construction, because it discretises the conformally
    #               invariant ENERGY rather than the pointwise operator law.
    #   "nachbin"   D = A2^T (1/M) S A1^T, the scheme of Nachbin, Milewski &
    #               Bush, Phys. Rev. Fluids 2, 034801 (2017): spline out,
    #               FFT, divide by the Jacobian, spline back.  Two independent
    #               interpolations, so NOT self-adjoint.  Kept for comparison;
    #               see variable_bottom.tex.
    scheme: str = "galerkin"


@dataclass
class Pool:
    bottom_function: Callable[[np.ndarray], np.ndarray]
    L: float
    H: float   # physical depth (used directly for flat case)
    conversion: ConversionMatrices = field(default_factory=ConversionMatrices)

    # Cached canonical-grid wavenumbers for the mapped DtoN (built lazily).
    _k_can: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    # Cached dense mapped DtoN operator (built lazily; see _build_mapped_operator).
    _D_map: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def is_mapped(self) -> bool:
        """True if conformal-mapping matrices are attached."""
        c = self.conversion
        return (c.M is not None and c.A1 is not None
                and c.A2 is not None and c.x_can is not None)

    def dton(self, phi, scheme=None):
        """
        Dirichlet-to-Neumann map on THIS pool's geometry.

        Flat pool:   spectral kernel  |k| tanh(|k| H)  on the physical grid.

        Mapped pool: see `_build_mapped_operator`. The default "galerkin" path
        discretises the conformally-invariant ENERGY; "nachbin" is the original
        pointwise chain, kept only so the comparison stays reproducible. The
        Nachbin operator is NOT self-adjoint and its energy form is indefinite --
        do not use it for physics. See `galerkin_dton.tex` and
        `dton_scheme_experiment/`.
        """
        if not self.is_mapped():
            # --- flat case: unchanged physics ---
            return DtoN(phi, self.H, self.L)

        scheme = scheme or self.conversion.scheme
        if scheme == "nachbin":
            c = self.conversion
            nodes = np.concatenate([phi, phi[:1]])          # (N,) -> (N+1,)
            f_can = c.A1.T @ nodes                          # -> fine canonical
            k = self._canonical_k()
            kabs = np.abs(k)
            f_can_z = np.real(ifft(kabs * np.tanh(kabs * c.H_can) * fft(f_can)))
            return c.A2.T @ (f_can_z / c.M)                 # (1/M) then back

        if scheme != "galerkin":
            raise ValueError(f"unknown DtoN scheme {scheme!r}; "
                             f"expected 'galerkin' or 'nachbin'")
        if self._D_map is None or self._D_map.shape[0] != phi.size:
            self._D_map = self._build_mapped_operator(phi.size)
        return self._D_map @ phi

    def _build_mapped_operator(self, N):
        """
        The mapped DtoN as a dense (N, N) matrix, built once per geometry.

        WHY THIS SHAPE.  In 2D the Dirichlet energy is conformally invariant, so

            int phi * D_phys[phi] dx  ==  int phi~ * D_can[phi~] dxi      (exact)

        The old chain discretised the POINTWISE law D_phys = (1/M) D_can instead,
        mapping out with A1^T and back with A2^T. Those are two independently
        built cubic-spline interpolants, and the continuum cancellation (the 1/M
        in the operator against the M in dx = M dxi) needs the map back to be the
        ADJOINT of the map out, not a second interpolation. It is not, so the
        discrete operator is asymmetric by 68% and its symmetric part has 18 of
        256 eigenvalues NEGATIVE -- modes of negative kinetic energy. At
        gamma = nu = 0 the bath energy then grows exponentially (5/s), at any dt.

        Discretising the ENERGY instead, with P the single physical -> canonical
        transfer, gives

            D = (dxi/dx) * P^T S P

        which is symmetric and positive semidefinite BY CONSTRUCTION for any P at
        any resolution, because S is a real circulant with the even nonnegative
        symbol |k|tanh(|k|H_can). M never appears: the metric is already carried
        by WHICH physical nodes A1 sends to each canonical node, and the explicit
        1/M was counting it twice. A2 and M are therefore unused here.

        This is a Galerkin projection of an exact nonnegative form, which is why
        it is stable -- unlike the naive 0.5*(D + D^T), which is symmetric but
        still has the 18 negative eigenvalues and is not a discretisation of
        anything.

        Also about 67x cheaper per application than the Nachbin chain at N=256,
        since one dense matvec replaces two 2048-wide interpolations plus an FFT.
        Numbers: dton_scheme_experiment/RESULTS.md.
        """
        c = self.conversion

        # E: (N+1, N) periodic wrap -- the matrix form of the concatenate the
        # nachbin path does, needed because A1 carries the extra spline end node.
        E = np.zeros((N + 1, N))
        E[np.arange(N), np.arange(N)] = 1.0
        E[N, 0] = 1.0

        P = c.A1.T @ E                                   # (n_fine, N)
        k = self._canonical_k()
        kabs = np.abs(k)
        sym = kabs * np.tanh(kabs * c.H_can)
        SP = np.real(ifft(sym[:, None] * fft(P, axis=0), axis=0))

        xi = c.x_can
        dxi = (xi[-1] - xi[0]) / (len(xi) - 1)           # robust to text rounding
        D = (dxi / (self.L / N)) * (P.T @ SP)

        # The original bug was SILENT: an indefinite operator was returned and
        # used. These are cheap and run once, so assert rather than hope.
        scale = np.abs(D).max()
        asym = np.abs(D - D.T).max() / scale
        lmin = np.linalg.eigvalsh(0.5 * (D + D.T)).min()
        const = np.abs(D @ np.ones(N)).max() / scale
        if asym > 1e-12:
            raise ValueError(f"mapped DtoN not self-adjoint: {asym:.2e}")
        if lmin < -1e-10 * scale:
            raise ValueError(f"mapped DtoN not positive: min eig {lmin:.2e}")
        if const > 1e-6:
            # A uniform surface potential must drive no flow. This one tests the
            # IMPORTED arrays, not the discretisation, so it can genuinely fail.
            raise ValueError(f"mapped DtoN does not kill constants: {const:.2e}")
        return D

    def _canonical_k(self):
        """FFT wavenumbers on the uniform canonical grid x_can."""
        if self._k_can is None:
            x = self.conversion.x_can
            n = len(x)
            # Mean spacing: robust to the few-digit rounding in the data files.
            dxi = (x[-1] - x[0]) / (n - 1)
            # Same convention as the flat operators, fftfreq(N, d=L/N): k is
            # built from the true spacing of the grid it acts on.
            self._k_can = 2 * np.pi * fftfreq(n, d=dxi)
        return self._k_can


@dataclass
class InitialConditions:
    eta0: np.ndarray
    phi0: np.ndarray


# ============================================================
# WAVE SIMULATION (NO KNOWLEDGE OF RENDERING)
# ============================================================

@dataclass
class WaveSimulation:
    pool: Pool
    physical: PhysicalParams
    N: int
    init: InitialConditions

    dx: float = field(init=False)
    X_s: np.ndarray = field(init=False)
    eta: np.ndarray = field(init=False)
    phi: np.ndarray = field(init=False)
    t: float = 0.0

    def __post_init__(self):
        self.dx = self.pool.L / self.N
        self.X_s = np.arange(-self.pool.L/2, self.pool.L/2, self.dx)
        self.eta = self.init.eta0.copy()
        self.phi = self.init.phi0.copy()
        self._phi_z = np.zeros_like(self.eta)

    # -- gravity in the (shaking) bath frame -------------------------------
    def g_of_t(self, t=None):
        """Modulated gravity g0*(1 + gamma*sin(Omega*t)).  The droplet feels the
        same g(t) the fluid does, because both live in the vibrating bath frame."""
        p = self.physical
        if t is None:
            t = self.t
        return p.g0 * (1 + p.gamma * np.sin(p.Omega * t))

    # -- the Stormer-Verlet split, exposed -----------------------------------
    def kick(self, half_dt, pressure=None):
        """
        Half-kick of phi at the CURRENT self.t.  Does not advance time.

            phi += half_dt * ( -g(t)*eta + (sigma/rho)*eta_xx + 2*nu*phi_xx
                               - pressure/rho )

        `pressure` is the droplet reaction P(x) in dyn/cm^2; None means zero.
        The whole RHS is built from the pre-kick phi, which reproduces the
        original scheme's use of `phi_half` in the closing viscous term.
        """
        p = self.physical
        L = self.pool.L

        rhs = (-self.g_of_t() * self.eta
               + p.sigma / p.rho * second_derivative(self.eta, L)
               + 2 * p.nu * second_derivative(self.phi, L))
        if pressure is not None:
            rhs = rhs - pressure / p.rho

        self.phi = self.phi + half_dt * rhs

    def drift(self, dt):
        """
        Advance eta by a full step and move time to t + dt.

        Returns dton(phi), which the caller can reuse to build d(eta)/dt for a
        contact dashpot without paying for a second DtoN.
        """
        p = self.physical
        L = self.pool.L

        phi_z = self.pool.dton(self.phi)
        self.eta = self.eta + dt * (phi_z + 2 * p.nu * second_derivative(self.eta, L))
        self.t += dt
        self._phi_z = phi_z
        return phi_z

    def eta_dot(self):
        """d(eta)/dt from the most recent drift (needs `drift` to have run)."""
        return self._phi_z + 2 * self.physical.nu * second_derivative(self.eta, self.pool.L)

    def step(self, dt, pressure_begin=None, pressure_end=None):
        """
        One Stormer-Verlet step.  `wave.step(dt)` is the original, unforced
        behaviour; the two pressure arguments are the droplet reaction evaluated
        at t and at t+dt respectively.
        """
        self.kick(dt / 2, pressure_begin)
        self.drift(dt)
        self.kick(dt / 2, pressure_end)

    def fork(self):
        """
        A droplet-free copy of this wave state -- the 'ghost surface'.

        `pool` and `physical` are shared BY REFERENCE on purpose: for a mapped
        pool the conversion matrices are ~4 MB each and a deepcopy per impact
        would be ruinous.  Sharing is safe because nothing in `Pool` mutates
        during stepping (its only mutable field, `_k_can`, is an idempotent
        cache).  Only (eta, phi, t) are actually copied.
        """
        ghost = WaveSimulation(
            pool=self.pool, physical=self.physical, N=self.N,
            init=InitialConditions(self.eta.copy(), self.phi.copy()),
        )
        ghost.t = self.t
        return ghost

    def energy(self):
        """
        Wave energy per unit transverse length (erg/cm), matching Test 5 of
        HQA_Sanity_Checks.ipynb:

            E = 1/2 rho int phi*phi_z + 1/2 rho g int eta^2 - 1/2 sigma int eta*eta_xx

        The surface-tension term is written with `second_derivative`, the same
        operator the kick uses. The equivalent-looking +1/2 sigma int eta_x^2 with
        `spectral_derivative` zeroes the Nyquist mode, which the kick keeps; a
        mapped operator puts a little energy there, and that version then shows a
        dt-independent false drift (4.4e-4 on the three-cavity pool).
        """
        p = self.physical
        L = self.pool.L
        dx = self.dx
        ke = 0.5 * p.rho * dx * float(self.phi @ self.pool.dton(self.phi))
        pe_g = 0.5 * p.rho * self.g_of_t() * dx * float(self.eta @ self.eta)
        pe_s = -0.5 * p.sigma * dx * float(self.eta @ second_derivative(self.eta, L))
        return {"ke": ke, "pe_g": pe_g, "pe_sigma": pe_s, "total": ke + pe_g + pe_s}


# ============================================================
# DROP SYSTEM
# ============================================================

@dataclass
class Drop:
    """
    One droplet.  The geometry is 2D (x, z), so this is really an infinite
    cylinder and EVERY quantity below is per unit transverse length:

        mass  m   [g/cm]        force F_N [dyn/cm = g/s^2]
        k         [g/(s^2 cm)]  c         [g/(s cm)]

    which is what makes  P = F_N / width  come out in dyn/cm^2.
    """
    drop_id: int
    x: float
    y: float
    vx: float
    vy: float
    radius: float = 0.04
    density: float = 0.95

    # --- per-step cached contact state (written by DropSystem.update_forces) ---
    contact: bool = False
    F_N: float = 0.0       # normal force per unit length, dyn/cm
    slope: float = 0.0     # d(eta)/dx read under the droplet
    delta: float = 0.0     # penetration, cm
    e_read: float = 0.0    # kernel-averaged surface height under the droplet, cm

    @property
    def mass(self) -> float:
        """Mass per unit transverse length, g/cm."""
        return self.density * np.pi * self.radius ** 2


@dataclass
class ContactModel:
    """
    Linear spring (+ optional dashpot) contact law.

        F_N = max( k*delta + c*d(delta)/dt , 0 )

    `mode` selects what surface the droplet measures itself against:

      "ghost"  the droplet-free fork made at impact.  This is the physically
               motivated choice -- the droplet does not chase its own dimple --
               but the surface it READS is then not the surface it PUSHES on, so
               the discrete read/spread adjointness is broken and the contact
               INJECTS energy.  See the module docs and `Simulation.energy()`.

      "real"   the actual surface, with NO ghost at all.  Read and spread are
               exact adjoints, so the energy budget closes to integrator error.
               But the droplet then sits in the crater it is digging, and that
               crater lags behind a moving droplet -- so the droplet is always
               climbing backwards out of its own hole.  Measured on the walking
               case, that self-drag is 89% of the NET horizontal impulse, even
               though it is only ~10% of the instantaneous slope (the ambient
               wave's slope is bigger but oscillates in sign and cancels).  Use
               this for vertical physics and energy checks, not for walking.

      "hybrid" depth from the REAL surface, slope from the GHOST.  The depth
               term is what broke the energy balance in "ghost" mode, and the
               slope term is what carries the self-drag in "real" mode, so
               taking each from the side that behaves is the useful default for
               horizontal dynamics.
    """
    k: float                              # spring, g/(s^2 cm)
    c: float = 0.0                        # dashpot, g/(s cm)
    mode: str = "hybrid"                  # "ghost" | "real" | "hybrid"
    air_drag: float = 0.0                 # g/(s cm); acts at ALL times, not just contact
    kernel_sigma: Optional[float] = None  # cm; None -> max(radius, 1.5*dx)

    # --- force law -------------------------------------------------------
    # "linear"       : F = k*delta                      (the original, default)
    # "capped_power" : F = min(F_max, F_max*(delta/delta_c)^(-n))
    #                  i.e. a plateau F_max for delta < delta_c, decaying as
    #                  delta^(-n) beyond it.  Parameterised by (F_max, delta_c, n)
    #                  rather than (k, n, F_max) because those three are
    #                  interpretable: force plateau, crossover depth, decay rate.
    force_law: str = "linear"
    F_max: Optional[float] = None         # dyn/cm
    delta_c: Optional[float] = None       # cm
    n: float = 1.0                        # decay exponent (positive)

    @staticmethod
    def from_contact_time(t_c, mass, added_mass, c=0.0, mode="hybrid",
                          kernel_sigma=None) -> "ContactModel":
        """
        Build the model from a target contact time.

        Uses the REDUCED mass mu = m*m_a/(m+m_a), because the contact oscillator
        runs against the entrained fluid as well as the droplet:

            t_c = pi*sqrt(mu/k)   =>   k = mu*(pi/t_c)^2

        Deriving k from the bare m instead makes the spring too stiff by a
        factor m/mu (about 1.5x on the default flat pool).
        """
        mu = mass * added_mass / (mass + added_mass)
        return ContactModel(k=mu * (np.pi / t_c) ** 2, c=c, mode=mode,
                            kernel_sigma=kernel_sigma)


def contact_force(model, delta):
    """
    Contact force F(delta), dyn/cm.  MUST stay consistent with
    `contact_potential` below -- F = dU/d(delta) -- or the energy diagnostics
    silently become meaningless.
    """
    if model.force_law == "linear":
        return model.k * delta
    if model.force_law == "capped_power":
        if delta <= model.delta_c:
            return model.F_max
        return model.F_max * (delta / model.delta_c) ** (-model.n)
    raise ValueError(f"unknown force_law {model.force_law!r}")


def contact_potential(model, delta):
    """
    U(delta) = integral_0^delta F ddelta', erg/cm.  The pressure on the fluid is
    dU/d(eta) = U'(delta)*G = F*G, so the variational structure (and with it the
    whole conservation framework) carries over to ANY force law provided this
    matches `contact_force`.

    For the capped power law, with d_c = delta_c:
        delta <= d_c :  U = F_max*delta
        delta >  d_c :  U = F_max*d_c + F_max*d_c^n * (delta^(1-n) - d_c^(1-n))/(1-n)
        n == 1       :  U = F_max*d_c * (1 + ln(delta/d_c))        [log branch]

    For n > 1 the tail integral converges, so U is BOUNDED as delta -> infinity:
        U_inf = F_max*d_c*(1 + 1/(n-1))
    which is a finite energy barrier -- above it the droplet punches through.
    """
    if delta <= 0.0:
        return 0.0
    if model.force_law == "linear":
        return 0.5 * model.k * delta ** 2
    if model.force_law == "capped_power":
        Fm, dc, n = model.F_max, model.delta_c, model.n
        if delta <= dc:
            return Fm * delta
        if abs(n - 1.0) < 1e-12:
            return Fm * dc * (1.0 + np.log(delta / dc))
        return Fm * dc + Fm * dc ** n * (delta ** (1 - n) - dc ** (1 - n)) / (1 - n)
    raise ValueError(f"unknown force_law {model.force_law!r}")


def energy_barrier(model):
    """Work the contact can absorb before the droplet keeps going, or inf."""
    if model.force_law == "linear" or model.n <= 1.0:
        return np.inf
    return model.F_max * model.delta_c * (1.0 + 1.0 / (model.n - 1.0))


@dataclass
class DropSystem:
    """
    Single-droplet dynamics coupled to the wave field.

    Multi-droplet is not architecturally precluded -- `update_forces` already
    sums each droplet's pressure onto one grid field -- but the ghost is the
    piece that would need thought: one SHARED ghost omitting all droplet
    pressures generalizes at O(1) wave solves, whereas a ghost per droplet
    would cost O(n).
    """
    drops: List[Drop] = field(default_factory=list)
    model: Optional[ContactModel] = None
    kernel: Optional[PressureKernel] = None

    ghost: Optional["WaveSimulation"] = None   # live only during an impact
    pressure: Optional[np.ndarray] = None      # current P(x) on the grid
    added_mass: float = 0.0

    _next_id: int = 0

    def add_drop(self, x, y, vx, vy, radius=0.04, density=0.95):
        d = Drop(self._next_id, x, y, vx, vy, radius=radius, density=density)
        self.drops.append(d)
        self._next_id += 1
        return d

    # -- setup ---------------------------------------------------------------
    def bind(self, wave: "WaveSimulation"):
        """
        Build the kernel against this wave's grid and report the added mass.
        Must be called once before stepping.
        """
        if not self.drops:
            return
        if self.model is None:
            raise ValueError("DropSystem.model must be set before bind()")

        R = self.drops[0].radius
        s = self.model.kernel_sigma
        if s is None:
            # physics sets the width (droplet footprint); the grid only floors it
            s = max(R, 1.5 * wave.dx)
        self.kernel = PressureKernel(X_s=wave.X_s, L=wave.pool.L, dx=wave.dx, s=s)
        self.added_mass = self.kernel.added_mass(wave.pool, wave.physical.rho)
        self.pressure = None

    def reduced_mass(self, d: Drop) -> float:
        m, ma = d.mass, self.added_mass
        return m * ma / (m + ma)

    # -- the four calls the orchestrator makes, in step order ----------------
    def kick(self, half_dt, g_t):
        """Velocity half-kick.  Forces are the ones cached by update_forces."""
        D = self.model.air_drag
        for d in self.drops:
            m = d.mass
            # air drag acts during flight as well as contact, unlike the
            # contact-proportional drag the walker literature also carries
            d.vx += half_dt * (-d.F_N * d.slope / m - D * d.vx / m)
            d.vy += half_dt * (-g_t + d.F_N / m - D * d.vy / m)

    def drift(self, dt):
        for d in self.drops:
            d.x += dt * d.vx
            d.y += dt * d.vy

    def update_forces(self, wave: "WaveSimulation"):
        """
        The single force evaluation of the step, at the NEW time.

        Reads the reference surface through the kernel, forms the spring force,
        and spreads it back as a pressure using the SAME kernel weights.
        """
        if not self.drops:
            self.pressure = None
            return

        # Which surface supplies the DEPTH, and which supplies the SLOPE.
        #   ghost  : both from the droplet-free fork  (injects energy)
        #   real   : both from the actual surface     (adds self-drag)
        #   hybrid : depth from real, slope from ghost
        mode = self.model.mode
        g = self.ghost
        depth_ref = wave if (mode in ("real", "hybrid") or g is None) else g
        slope_ref = wave if (mode == "real" or g is None) else g
        S = depth_ref.eta
        S_x = spectral_derivative(slope_ref.eta, wave.pool.L)

        P = np.zeros_like(wave.eta)
        any_force = False

        for d in self.drops:
            # wrap the droplet back into the periodic box
            L = wave.pool.L
            d.x = (d.x + L / 2) % L - L / 2

            w = self.kernel.weights(d.x)
            d.e_read = self.kernel.read(w, S)
            d.slope = self.kernel.read(w, S_x)
            d.delta = d.e_read - (d.y - d.radius)

            if d.delta > 0.0:
                # d(delta)/dt: surface rise under the drop (advected) minus drop fall
                e_dot = self.kernel.read(w, depth_ref.eta_dot()) + d.vx * d.slope
                F = (contact_force(self.model, d.delta)
                     + self.model.c * (e_dot - d.vy))
                d.F_N = max(F, 0.0)          # a dashpot must never pull the drop back
                d.contact = True
            else:
                d.F_N = 0.0
                d.contact = False

            if d.F_N > 0.0:
                P += self.kernel.spread(w, d.F_N)
                any_force = True

        self.pressure = P if any_force else None

    def manage_ghost(self, wave: "WaveSimulation"):
        """Fork the ghost at impact, drop it at release."""
        if self.model.mode == "real":
            return          # "real" never forks a ghost at all
        in_contact = any(d.contact for d in self.drops)
        if in_contact and self.ghost is None:
            # forked from a fully formed state at t+dt, where ghost.eta == wave.eta,
            # so delta is continuous across the fork
            self.ghost = wave.fork()
        elif not in_contact and self.ghost is not None:
            self.ghost = None

    # -- diagnostics ---------------------------------------------------------
    def energy(self, g_t):
        """Droplet kinetic + gravitational + spring energy, per unit length."""
        ke = pe = sp = 0.0
        for d in self.drops:
            ke += 0.5 * d.mass * (d.vx ** 2 + d.vy ** 2)
            pe += d.mass * g_t * d.y
            if d.contact:
                sp += contact_potential(self.model, d.delta)
        return {"ke": ke, "pe_g": pe, "spring": sp, "total": ke + pe + sp}


# ============================================================
# SIMULATION RESULT (STORED FOR POST-VIS)
# ============================================================

@dataclass
class SimulationResult:
    surfaces: np.ndarray
    times: np.ndarray
    drop_states: List[List[tuple]]
    X_s: np.ndarray
    pool_bottom_function: Callable[[np.ndarray], np.ndarray]
    energies: Optional[np.ndarray] = None
    volumes: Optional[np.ndarray] = None
    drop_radius: Optional[float] = None


# ============================================================
# SIMULATION ORCHESTRATOR
# ============================================================

@dataclass
class Simulation:
    wave: WaveSimulation
    drops: DropSystem
    comp: ComputationalParams
    renderer: Optional["Renderer"] = None

    dt: float = field(init=False)
    T: float = field(init=False)

    def __post_init__(self):
        self.dt = self.comp.dt_factor * self.wave.dx
        self.T = self.comp.T

    def step(self):
        """
        One coupled step: velocity-Verlet on the droplet interleaved with
        Stormer-Verlet on the wave, second order throughout.

            1. half-kick both, using the force cached at t
            2. drift both to t+dt
            3. advance the ghost to t+dt   (it never feels the droplet)
            4. ONE force evaluation at t+dt
            5. half-kick both with the new force
            6. fork / drop the ghost

        Step 3 is what makes this explicit.  Because the ghost is independent of
        the droplet, eta_ghost(t+dt) -- and hence F_N(t+dt) -- is known before
        the wave's closing kick needs it.  Reading delta off the real surface
        instead makes the coupling implicit, which is why "real" mode is one
        order less tidy (it reads the already-drifted eta, which is fine, but
        the closing kick then sees a pressure built from a half-updated state).
        """
        w, d, dt = self.wave, self.drops, self.dt

        if not d.drops:
            w.step(dt)                      # exact legacy path, bit-identical
            if self.renderer:
                self.renderer.draw_live(w, d)
            return

        g_n = w.g_of_t()

        w.kick(dt / 2, d.pressure)          # 1
        d.kick(dt / 2, g_n)

        w.drift(dt)                         # 2   w.t -> t + dt
        d.drift(dt)

        if d.ghost is not None:             # 3
            d.ghost.step(dt)

        d.update_forces(w)                  # 4

        g_n1 = w.g_of_t()                   # w.t is now t + dt
        w.kick(dt / 2, d.pressure)          # 5
        d.kick(dt / 2, g_n1)

        d.manage_ghost(w)                   # 6

        if self.renderer:
            self.renderer.draw_live(w, d)

    def energy(self):
        """Total energy per unit transverse length: wave + droplet + spring."""
        e_w = self.wave.energy()
        e_d = self.drops.energy(self.wave.g_of_t())
        return {"wave": e_w["total"], "drop": e_d["total"],
                "total": e_w["total"] + e_d["total"]}

    def run(self) -> SimulationResult:
        n_total = int(self.T / self.dt)

        # bind the kernel and prime the force cache so the very first half-kick
        # sees a force consistent with the initial state
        self.drops.bind(self.wave)
        self.drops.update_forces(self.wave)

        # Determine the indices where we save the solution (0, save_every, ...)
        save_indices = np.arange(0, n_total, self.comp.save_every)
        n_saves = len(save_indices)

        surfaces = np.zeros((n_saves, self.wave.N))
        times = np.zeros(n_saves)
        energies = np.zeros(n_saves)
        volumes = np.zeros(n_saves)
        drop_states = []

        save_i = 0   # location in save_indices

        for i in range(n_total):
            self.step()

            if save_i < n_saves and i == save_indices[save_i]:
                surfaces[save_i] = self.wave.eta.copy()
                times[save_i] = self.wave.t
                drop_states.append([
                    (d.x, d.y, d.vx, d.vy, d.contact, d.delta, d.F_N)
                    for d in self.drops.drops
                ])
                energies[save_i] = self.energy()["total"]
                volumes[save_i] = float(self.wave.eta.mean())
                save_i += 1

        return SimulationResult(
            surfaces=surfaces,
            times=times,
            drop_states=drop_states,
            X_s=self.wave.X_s.copy(),
            pool_bottom_function=self.wave.pool.bottom_function,
            energies=energies,
            volumes=volumes,
            drop_radius=(self.drops.drops[0].radius if self.drops.drops else None),
        )



# ============================================================
# RENDERER (USES YOUR VIEWER + ANIM EXPORT)
# ============================================================

class Renderer:
    def __init__(self, draw_radius, ylims, interactive=False):
        self.draw_radius = draw_radius
        self.ylims = ylims
        self.interactive = interactive

    def draw_live(self, wave: WaveSimulation, drops: DropSystem):
        if not self.interactive:
            return
        plt.cla()
        ax = plt.gca()
        wave_drawer(
            wave.eta, wave.X_s, wave.pool.bottom_function,
            self.draw_radius, self.ylims, ax=ax
        )
        for d in drops.drops:
            ax.add_patch(plt.Circle((d.x, d.y), d.radius, zorder=5,
                                    color=('orangered' if d.contact else 'red'),
                                    fill=True))
        ax.set_title(f"t={wave.t:.4f}")
        plt.pause(0.001)

    def interactive_viewer(self, result: SimulationResult,
                           draw_radius=None, ylims=None):
        if draw_radius is None:
            draw_radius = self.draw_radius
        if ylims is None:
            ylims = self.ylims

        interactive_wave_viewer(
            result.surfaces, result.X_s,
            result.pool_bottom_function,
            draw_radius, ylims,
            drop_states=result.drop_states,
            drop_radius=result.drop_radius,
        )

    def export_animation(self, result: SimulationResult,
                         filename="out.mp4", fps=30,
                         draw_radius=None, ylims=None):
        if draw_radius is None:
            draw_radius = self.draw_radius
        if ylims is None:
            ylims = self.ylims

        interval = 1000 / fps

        export_wave_animation(
            filename, result.surfaces, result.X_s,
            result.pool_bottom_function, draw_radius, ylims,
            interval=interval, dpi=150,
            drop_states=result.drop_states,
            drop_radius=result.drop_radius,
        )


# ============================================================
# HELPER FUNCTIONS FOR FLAT OR NONFLAT SURFACE
# ============================================================
# ============================================================
# POOL FACTORY (FLAT + PIECEWISE + MAPPED)
# ============================================================

def stokes_drag_per_length(R, mu_air=1.81e-4):
    """
    Air drag coefficient per unit transverse length, g/(s cm).

    Stokes drag on a sphere is 6*pi*mu*R*v (dyn). This geometry is 2D, so every
    droplet quantity is per unit transverse length; smearing the real droplet
    over its own diameter 2R gives

        D = 6*pi*mu_air*R / (2R) = 3*pi*mu_air

    which is independent of R. mu_air = 1.81e-4 g/(cm s) at 20 C.

    Note this is ONLY the flight-phase air drag. The walker literature's drag
    also carries a contact term proportional to F_N (Molacek & Bush), which is
    the larger of the two for a real walker; in "real" contact mode this model
    already generates a contact-proportional horizontal force of its own (the
    self-drag), so the two would likely double-count.
    """
    return 3.0 * np.pi * mu_air


def faraday_wavenumber(physical, H, k_max=200.0, n=400000):
    """
    Wavenumber of the subharmonic Faraday mode: the k whose natural frequency
    equals half the drive frequency, from  w0^2 = (g k + sigma k^3/rho) tanh(kH).
    """
    w = physical.Omega / 2.0
    k = np.linspace(1e-6, k_max, n)
    disp = (physical.g0 * k + physical.sigma / physical.rho * k ** 3) * np.tanh(k * H)
    return float(k[np.argmin(np.abs(disp - w ** 2))])


def faraday_threshold(pool, physical, N, dt, T=1.0,
                      lo=0.05, hi=8.0, iters=22, seed=0):
    """
    Smallest shaking amplitude `gamma` at which the BARE (droplet-free) bath is
    linearly unstable -- the Faraday threshold.

    Seeds the box mode NEAREST the subharmonic Faraday wavenumber and bisects on
    the growth of that mode's own Fourier amplitude.

    Do NOT seed broadband noise and watch max|eta|: the unstable mode starts at
    ~1/sqrt(N) of the total, so over a short window the decaying modes dominate
    and the test reports "stable" while the instability grows underneath. That
    failure is silent and gets WORSE as N grows -- at L=36, N=1536 it reported
    1.85 when the true threshold was below 0.8, which put a whole study deep in
    the supercritical regime.

    Why you need this at all: a walker lives just BELOW the threshold, where the
    bath's own free waves decay but the standing wave the droplet builds with its
    own impacts persists. The closer gamma sits to the threshold, the longer that
    wave persists -- the "memory" of the pilot-wave system.

    Note the threshold depends on the BOX, not only the fluid: it is lowest when
    an integer box mode lands on the Faraday wavenumber. Re-measure it whenever
    L or N changes.

    Returns the threshold gamma. Cost is ~iters bath integrations, so cache it.
    """
    L = pool.L
    kF = faraday_wavenumber(physical, pool.H)
    nF = max(1, int(round(kF * L / (2 * np.pi))))      # nearest box mode
    x = np.arange(-L / 2, L / 2, L / N)[:N]
    eta0 = 1e-8 * np.cos(2 * np.pi * nF * x / L)
    n_steps = int(T / dt)

    def growth(gamma):
        p = PhysicalParams(sigma=physical.sigma, rho=physical.rho, nu=physical.nu,
                           g0=physical.g0, gamma=gamma, Omega=physical.Omega)
        w = WaveSimulation(pool=pool, physical=p, N=N,
                           init=InitialConditions(eta0.copy(), np.zeros(N)))
        a0 = np.abs(fft(w.eta)[nF])
        for _ in range(n_steps):
            w.step(dt)
            if not np.isfinite(w.eta).all():
                return np.inf
        a1 = np.abs(fft(w.eta)[nF])
        if not np.isfinite(a1) or a1 <= 0 or a0 <= 0:
            return np.inf
        return np.log(a1 / a0) / T

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if growth(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def create_flat_pool(L, H):
    """Simple flat pool without mapping."""
    def bottom_fn(x):
        return -H * np.ones_like(x)

    conv = ConversionMatrices(
        M=None, A1=None, A2=None, x_can=None, H_can=H
    )

    return Pool(bottom_function=bottom_fn, L=L, H=H, conversion=conv)


def create_piecewise_pool(pool_parameters, ratio_extra):
    """
    Same as your old `pool_creator`, but returns a Pool object.
    """
    Lw1, Lw2, Lw3, Ls1, Ls2, hw1, hw2, hw3 = pool_parameters

    # Physical total length
    Ltot = Lw1 + Ls1 + Lw2 + Ls2 + Lw3
    L = Ltot * ratio_extra

    def bottom_fn(x):
        x_start = -Ltot / 2
        x1 = x_start
        x2 = x1 + Lw1
        x3 = x2 + Ls1
        x4 = x3 + Lw2
        x5 = x4 + Ls2
        x6 = x5 + Lw3

        y = np.zeros_like(x)
        y[(x>=x1)&(x<x2)] = -hw1
        y[(x>=x3)&(x<x4)] = -hw2
        y[(x>=x5)&(x<x6)] = -hw3
        return y

    # Flat DtoN depth = deepest depth
    H_effective = max(hw1, hw2, hw3)

    conv = ConversionMatrices(
        M=None,
        A1=None,
        A2=None,
        x_can=None,
        H_can=H_effective
    )

    return Pool(bottom_fn, L, H_effective, conversion=conv)


def attach_mapping_to_pool(pool: Pool, M, A1, A2, x_can, H_can=1.0,
                           scheme="galerkin"):
    """
    Makes a pool into a MAPPED pool.
    After this: DtoN via mapping (M, A1, A2, x_can).

    `scheme` picks the discretisation once, here, and the operator is built
    once on first use:

      "galerkin"  symmetric, positive semidefinite, 64x cheaper. Needs only
                  A1 and x_can -- A2 and M are unused.
      "nachbin"   the published two-interpolation chain (Nachbin, Milewski &
                  Bush 2017). Needs all four. Not self-adjoint.
    """
    if scheme not in ("galerkin", "nachbin"):
        raise ValueError(f"scheme must be 'galerkin' or 'nachbin', got {scheme!r}")
    pool.conversion = ConversionMatrices(
        M=M,
        A1=A1,
        A2=A2,
        x_can=x_can,
        H_can=H_can,
        scheme=scheme,
    )
    pool._D_map = None          # a new mapping invalidates any cached operator
    return pool


def make_traveling_IC_flat(eta0, v, phys: PhysicalParams, H, L):
    """
    Creates traveling-wave IC:
    
    phi_z = -v*eta_x - 2*nu*eta_xx
    phi = NtoD(phi_z)
    """
    nu = phys.nu
    eta_x = spectral_derivative(eta0, L)
    eta_xx = second_derivative(eta0, L)
    phi_z = -v * eta_x - 2 * nu * eta_xx
    phi0 = NtoD(phi_z, H, L)
    return InitialConditions(eta0, phi0)
