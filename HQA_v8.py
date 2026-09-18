import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from scipy.fft import fft, ifft, fftfreq
from dataclasses import dataclass, field
from typing import Callable, Optional, List


# ============================================================
#  ORIGINAL USER VISUALIZATION FUNCTIONS (UNMODIFIED)
# ============================================================

def wave_drawer(eta, X_s, pool_shape_function, draw_radius, ylims, ax=None):
    if ax is None:
        ax = plt.gca()
    ax.plot(X_s, eta, color='blue')
    y_bottom = pool_shape_function(X_s)
    ax.plot(X_s, y_bottom, color='black')
    ax.fill_between(X_s, y_bottom, eta, where=(y_bottom < eta),
                    color='lightblue', alpha=0.5)
    ax.set_aspect('equal', 'box')
    ax.set_xlim(-draw_radius, draw_radius)
    ax.set_ylim(ylims[0], ylims[1])
    ax.minorticks_on()
    ax.grid(which='major', linestyle='-', linewidth=0.8, color='gray')
    ax.grid(which='minor', linestyle=':', linewidth=0.4, color='lightgray')


def interactive_wave_viewer(surfaces, X_s, pool_shape_function, draw_radius, ylims):
    fig, ax = plt.subplots(figsize=(32, 4))
    idx = 0
    n = len(surfaces)

    wave_drawer(surfaces[0], X_s, pool_shape_function, draw_radius, ylims, ax)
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
        wave_drawer(surfaces[idx], X_s, pool_shape_function, draw_radius, ylims, ax)
        ax.set_title(f"Frame {idx}")
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()


def export_wave_animation(
    filename, surfaces, X_s, pool_shape_function, draw_radius, ylims,
    interval=100, dpi=150
):
    fig, ax = plt.subplots(figsize=(20, 6))

    def update(frame):
        ax.clear()
        wave_drawer(surfaces[frame], X_s, pool_shape_function, draw_radius, ylims, ax)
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


@dataclass
class Pool:
    bottom_function: Callable[[np.ndarray], np.ndarray]
    L: float
    H: float   # physical depth (used directly for flat case)
    conversion: ConversionMatrices = field(default_factory=ConversionMatrices)

    # Cached canonical-grid wavenumbers for the mapped DtoN (built lazily).
    _k_can: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def is_mapped(self) -> bool:
        """True if conformal-mapping matrices are attached."""
        c = self.conversion
        return (c.M is not None and c.A1 is not None
                and c.A2 is not None and c.x_can is not None)

    def dton(self, phi):
        """
        Dirichlet-to-Neumann map on THIS pool's geometry.

        Flat pool:   spectral kernel  |k| tanh(|k| H)  on the physical grid.
        Mapped pool: conformal map to the canonical flat strip (H_can), do the
                     spectral DtoN there, divide by the Jacobian factor M, then
                     map back to the physical grid:

            phi_z_phys = A2^T @ [ (1/M) * iFFT( |k| tanh(|k| H_can) * FFT( A1^T @ nodes ) ) ]

        where `nodes` is phi extended by one periodic node (256 -> 257) because
        A1 stores cubic-spline coefficients that need the extra end node.
        """
        if not self.is_mapped():
            # --- flat case: unchanged physics ---
            return DtoN(phi, self.H, self.L)

        c = self.conversion

        # 1. Physical (256) -> spline nodes (257) by periodic wrap.
        #    The extra node is required by the cubic-spline oversampling.
        nodes = np.concatenate([phi, phi[:1]])          # (257,)

        # 2. Evaluate spline onto the uniform canonical fine grid (2048).
        #    A1 is stored (257, 2048); columns are the per-node weights.
        f_can = c.A1.T @ nodes                          # (2048,)

        # 3. Spectral DtoN on the canonical strip (H_can).
        k = self._canonical_k()
        kabs = np.abs(k)
        f_can_z = np.real(ifft(kabs * np.tanh(kabs * c.H_can) * fft(f_can)))

        # 4. Jacobian correction on the fine grid, then map back to physical.
        f_can_z = f_can_z / c.M                          # (1/M) on fine grid
        phi_z = c.A2.T @ f_can_z                         # (2048,)->(256,)
        return phi_z

    def _canonical_k(self):
        """FFT wavenumbers on the uniform canonical grid x_can."""
        if self._k_can is None:
            x = self.conversion.x_can
            n = len(x)
            # Mean spacing: robust to the few-digit rounding in the data files.
            dxi = (x[-1] - x[0]) / (n - 1)
            # NOTE: the flat operators in this module build k as
            #   fftfreq(N, d=(2*L)/N) == fftfreq(N, d=2*dx),
            # i.e. they use TWICE the true grid spacing. We match that same
            # convention here so the canonical DtoN is consistent with the rest
            # of the flat physics (and so an identity map reproduces flat DtoN).
            self._k_can = 2 * np.pi * fftfreq(n, d=dxi)
        return self._k_can


@dataclass
class InitialConditions:
    eta0: np.ndarray
    phi0: np.ndarray


# ============================================================
# DROP SYSTEM
# ============================================================

@dataclass
class Drop:
    drop_id: int
    x: float
    y: float
    vx: float
    vy: float
    radius: float = 0.01
    contact: bool = False


@dataclass
class DropSystem:
    drops: List[Drop] = field(default_factory=list)
    _next_id: int = 0

    def add_drop(self, x, y, vx, vy, radius=0.01):
        d = Drop(self._next_id, x, y, vx, vy, radius)
        self.drops.append(d)
        self._next_id += 1
        return d
    
    def detect_contacts(self, eta, X_s):
        for d in self.drops:
            idx = np.argmin(np.abs(X_s - d.x))
            eta_here = eta[idx]
            if d.y - d.radius <= eta_here:
                d.contact = True
                d.y = eta_here + d.radius

    def update(self, dt, g_t, g_t_1):
        for d in self.drops:
            # Leapfrog integration
            vy_2 = d.vy +(g_t)*dt/2
            d.y += vy_2 * dt
            d.vy = vy_2 + (g_t_1)*dt/2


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

    def step(self, dt):
        sigma = self.physical.sigma
        rho = self.physical.rho
        nu = self.physical.nu
        g = self.physical.g0
        gamma = self.physical.gamma
        Omega = self.physical.Omega

        L = self.pool.L
        H = self.pool.H

        phi_half = self.phi + dt/2 * (
            -g*(1+gamma*np.sin(Omega*self.t))*self.eta
            + sigma/rho * second_derivative(self.eta, L)
            + 2*nu*second_derivative(self.phi, L)
        )

        phi_z = self.pool.dton(phi_half)

        eta_new = self.eta + dt * (phi_z + 2*nu*second_derivative(self.eta, L))

        phi_new = phi_half + dt/2 * (
            -g*(1+gamma*np.sin(Omega*(self.t+dt/2)))*eta_new
            + sigma/rho * second_derivative(eta_new, L)
            + 2*nu*second_derivative(phi_half, L)
        )

        self.eta = eta_new
        self.phi = phi_new
        self.t += dt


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
        w = self.wave
        phys = self.wave.physical
        g_t = phys.g0 * (1 + phys.gamma * np.sin(phys.Omega * w.t))
        g_t_1 = phys.g0 * (1 + phys.gamma * np.sin(phys.Omega * (w.t + self.dt)))

        self.wave.step(self.dt)
        self.drops.update(self.dt, g_t, g_t_1)
        self.drops.detect_contacts(self.wave.eta, self.wave.X_s)

        if self.renderer:
            self.renderer.draw_live(self.wave, self.drops)

    def run(self) -> SimulationResult:
        n_total = int(self.T / self.dt)

        # Determine the indices where we save the solution (0, save_every, ...)
        save_indices = np.arange(0, n_total, self.comp.save_every)
        n_saves = len(save_indices)

        surfaces = np.zeros((n_saves, self.wave.N))
        times = np.zeros(n_saves)
        drop_states = []

        save_i = 0   # location in save_indices

        for i in range(n_total):
            self.step()

            if save_i < n_saves and i == save_indices[save_i]:
                surfaces[save_i] = self.wave.eta.copy()
                times[save_i] = self.wave.t
                drop_states.append([
                    (d.x, d.y, d.vx, d.vy, d.contact) 
                    for d in self.drops.drops
                ])
                save_i += 1

        return SimulationResult(
            surfaces=surfaces,
            times=times,
            drop_states=drop_states,
            X_s=self.wave.X_s.copy(),
            pool_bottom_function=self.wave.pool.bottom_function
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
            ax.add_patch(plt.Circle((d.x, d.y), d.radius,
                                   color='red', fill=True))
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
            draw_radius, ylims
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
            interval=interval, dpi=150
        )


# ============================================================
# HELPER FUNCTIONS FOR FLAT OR NONFLAT SURFACE
# ============================================================
# ============================================================
# POOL FACTORY (FLAT + PIECEWISE + MAPPED)
# ============================================================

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


def attach_mapping_to_pool(pool: Pool, M, A1, A2, x_can, H_can=1.0):
    """
    Makes a pool into a MAPPED pool.
    After this: DtoN via mapping (M,A1,A2,x_can).
    """
    pool.conversion = ConversionMatrices(
        M=M,
        A1=A1,
        A2=A2,
        x_can=x_can,
        H_can=H_can
    )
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
