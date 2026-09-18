"""
sc_stripmap.py
==============

Schwarz-Christoffel conformal map from the canonical flat strip onto an
infinite fluid strip with a *rectilinear* ("skyline") bottom, and generation of
the mapping arrays used by the HQA_V7 solver.

Background
----------
The variable-depth Dirichlet-to-Neumann (DtoN) problem is reduced to one
dimension by conformally mapping the corrugated physical strip onto a uniform
strip of unit height, where the DtoN symbol is known exactly:

    DtoN_canonical  =  k * tanh(k * H_can),     H_can = 1.

The physical operator is recovered as

    DtoN_phys[phi](x) = (1/M) * DtoN_can[phi](xi),      M = |dZ/dw| = |J|^(1/2),

with M evaluated along the *undisturbed free surface*, and the physical sample
points x_j entering through their preimages xi_j = xi(x_j, 0).

Canonical domain
----------------
    w = xi + i*s,    0 <= s <= 1
    s = 0  : corrugated bottom (all polygon corners live here)
    s = 1  : flat free surface (corner-free)

Map derivative
--------------
With all corners on the bottom edge, the strip SC derivative is

    f'(w) = C * prod_k [ sinh( (pi/2) (w - xi_k) ) ]^{beta_k}

Each 90-degree rectilinear corner contributes beta_k = +-1/2, and the corner
exponents of a closed skyline sum to zero. sinh vanishes on the bottom edge at
w = xi_k (the corner) and is regular on the free surface; with sum(beta)=0 the
product is bounded and |f'| -> C at both ends; for an equal-depth channel C is simply the depth and *no
exponential end factor is required*. Unequal far-field depths would need an
additional linear-exponent term (not implemented; see `solve`).

Outputs
-------
`build_mapping_arrays` returns arrays in the solver's expected format:

    xi   (Nf,)        uniform fine canonical grid (FFT grid)
    A1   (Np+1, Nf)   cubic-spline evaluation: physical nodes -> fine grid
    A2   (Nf, Np)     fine canonical grid -> physical sample points
    M    (Nf,)        |f'| on the fine grid (free surface)
    xiN  (Np,)        canonical preimages of the uniform physical grid

Validation
----------
See `SC_Mapping_Validation.ipynb`. Key invariant: a *uniform*-depth pool must
reproduce the flat DtoN to machine precision. Because a strip map is fixed only
up to a translation/dilation along the strip, cross-checks against externally
supplied matrices are done at the DtoN level (gauge-invariant), not entrywise.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional

from scipy.special import roots_jacobi
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline


# ============================================================
# Quadrature helpers
# ============================================================

_GL_X, _GL_W = np.polynomial.legendre.leggauss(80)


def _fprime(w, xi, betas, C=1.0):
    """SC strip-map derivative f'(w) = C * prod sinh((pi/2)(w-xi_k))^beta_k.

    sinh is the correct building block for corners on the BOTTOM edge: it
    vanishes at w = xi_k (giving the (w-xi_k)^beta corner behaviour) and is
    finite and non-zero on the free surface Im w = 1. (tanh would place a pole
    exactly on the surface line.) With sum(beta_k) = 0 - automatic for a
    rectilinear skyline that returns to its far-field depth - the product is
    bounded and |f'| -> C at both ends.
    """
    w = np.asarray(w, dtype=complex)
    val = np.full(np.shape(w), C, dtype=complex)
    for xk, bk in zip(xi, betas):
        val = val * np.sinh((np.pi / 2.0) * (w - xk)) ** bk
    return val


def _segment_integral(a, b, xi, betas, C, n_gj=32):
    """
    Integral of f' over the real interval [a, b].

    If an endpoint coincides with a prevertex, the integrand has an algebraic
    singularity (w - xi_k)^{beta_k}; that endpoint is handled with Gauss-Jacobi
    quadrature, which absorbs the singularity exactly. Otherwise plain
    Gauss-Legendre is used.
    """
    if b <= a:
        return 0.0 + 0.0j

    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)

    ia = np.where(np.isclose(a, xi, atol=1e-12))[0]
    ib = np.where(np.isclose(b, xi, atol=1e-12))[0]
    ba = float(betas[ia[0]]) if len(ia) else 0.0
    bb = float(betas[ib[0]]) if len(ib) else 0.0

    if len(ia) or len(ib):
        # roots_jacobi(n, alpha, beta) integrates (1-x)^alpha (1+x)^beta f(x)
        xg, wg = roots_jacobi(n_gj, bb, ba)
        pts = mid + half * xg
        den = np.ones_like(pts, dtype=float)
        if len(ia):
            den = den * np.abs(pts - a) ** ba
        if len(ib):
            den = den * np.abs(b - pts) ** bb
        vals = _fprime(pts, xi, betas, C) / den
        return half ** (1.0 + ba + bb) * np.sum(wg * vals)

    pts = mid + half * _GL_X
    return half * np.sum(_GL_W * _fprime(pts, xi, betas, C))


def _bottom_image(xi, betas, C, targets, w0=None):
    """Cumulative integral of f' along the bottom edge (Im w = 0)."""
    xi = np.asarray(xi, float)
    targets = np.asarray(targets, float)
    if w0 is None:
        w0 = xi.min() - 8.0
    pts = np.unique(np.concatenate([[w0], xi, targets]))
    acc = 0.0 + 0.0j
    cum = {pts[0]: acc}
    for i in range(len(pts) - 1):
        acc = acc + _segment_integral(pts[i], pts[i + 1], xi, betas, C)
        cum[pts[i + 1]] = acc
    return np.array([cum[t] for t in targets])


# ============================================================
# Geometry
# ============================================================

@dataclass
class Skyline:
    """
    Rectilinear bottom profile of the fluid domain.

    Parameters
    ----------
    steps : list of (x_wall, depth_to_the_right)
        The bottom sits at `h_far` for x < steps[0][0]; at each x_wall the depth
        switches to the given value. Depths are positive (distance below z = 0).
        The final step must restore `h_far` so the channel is uniform at both
        ends.
    h_far : float
        Far-field depth on both sides.

    Only single-valued bottoms are representable (one depth per x): no overhangs.
    """
    steps: List[Tuple[float, float]]
    h_far: float

    def __post_init__(self):
        xs = [s[0] for s in self.steps]
        if list(xs) != sorted(xs):
            raise ValueError("steps must be sorted by x")
        if any(d <= 0 for _, d in self.steps):
            raise ValueError("depths must be positive")
        if self.h_far <= 0:
            raise ValueError("h_far must be positive")

    def depth(self, x):
        """Depth (positive) as a function of x."""
        x = np.atleast_1d(np.asarray(x, float))
        d = np.full(x.shape, self.h_far, dtype=float)
        for xw, dw in self.steps:
            d[x >= xw] = dw
        return d

    def bottom_z(self, x):
        """Bottom elevation z = -depth(x)."""
        return -self.depth(x)

    def corners(self):
        """
        Finite corners as (z_physical, beta), walking left to right.

        A wall where the bottom drops (depth increases) turns the boundary down
        then right: beta = -1/2 then +1/2. A rising wall does the opposite.
        """
        out = []
        prev = self.h_far
        for xw, dw in self.steps:
            if dw == prev:
                continue
            if dw > prev:      # bottom drops to a deeper level: wall goes DOWN
                out.append((complex(xw, -prev), +0.5))
                out.append((complex(xw, -dw), -0.5))
            else:              # bottom rises to a shallower level: wall goes UP
                out.append((complex(xw, -prev), -0.5))
                out.append((complex(xw, -dw), +0.5))
            prev = dw
        if prev != self.h_far:
            raise ValueError(
                "skyline must return to h_far on the right: append a final "
                "step restoring the far-field depth"
            )
        return out

    @property
    def is_flat(self):
        return len(self.corners()) == 0


# ============================================================
# The map
# ============================================================

class StripMap:
    """
    Schwarz-Christoffel map: canonical unit-height strip -> corrugated strip.

    >>> sky = Skyline(steps=[(-0.5, 1.5), (0.5, 1.0)], h_far=1.0)
    >>> smap = StripMap(sky).solve()
    >>> xi, A1, A2, M, xiN = smap.build_mapping_arrays(x_phys)
    """

    def __init__(self, skyline: Skyline):
        self.sky = skyline
        cs = skyline.corners()
        self.z_corners = np.array([c for c, _ in cs], dtype=complex)
        self.betas = np.array([b for _, b in cs], dtype=float)
        self.n = len(cs)
        self.C = skyline.h_far          # far-field |f'| equals the far-field depth
        self.xi_pre: Optional[np.ndarray] = None
        self.residual: Optional[float] = None

    # ---------- parameter problem ----------
    def _targets(self):
        return np.diff(self.z_corners)

    def _residuals(self, params):
        xi = self._unpack(params)
        z = _bottom_image(xi, self.betas, self.C, xi)
        return np.concatenate([(np.diff(z) - self._targets()).real,
                               (np.diff(z) - self._targets()).imag])

    @staticmethod
    def _pack(xi):
        return np.concatenate([[xi[0]], np.log(np.diff(xi))])

    @staticmethod
    def _unpack(params):
        x0 = params[0]
        gaps = np.exp(params[1:])
        return np.concatenate([[x0], x0 + np.cumsum(gaps)])

    def solve(self, verbose: bool = False, x_scale_guess: Optional[float] = None):
        """
        Solve the SC parameter problem for the prevertex positions.

        Unknowns are the prevertices xi_k on the bottom edge, parametrised
        through log-gaps so ordering is preserved automatically. Residuals match
        the complex displacement between consecutive corner images to the target
        geometry.

        Covers the equal far-field depth case, where the tanh factors alone fix
        both end widths (C = h_far).
        """
        if self.n == 0:
            self.xi_pre = np.array([])
            self.residual = 0.0
            return self

        scale = x_scale_guess if x_scale_guess else max(self.C, 1e-6)
        g = np.array([z.real for z in self.z_corners], float) / scale
        for i in range(1, len(g)):
            if g[i] <= g[i - 1]:
                g[i] = g[i - 1] + 0.25
        p0 = self._pack(g)

        sol = least_squares(self._residuals, p0, method="trf",
                            xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20000)
        self.xi_pre = self._unpack(sol.x)
        self.residual = float(np.linalg.norm(sol.fun))

        if verbose:
            print(f"[StripMap] parameter problem: residual={self.residual:.3e}, "
                  f"nfev={sol.nfev}")
            print(f"[StripMap] prevertices: {self.xi_pre}")
        if self.residual > 1e-6:
            print(f"[StripMap] WARNING: parameter-problem residual "
                  f"{self.residual:.2e} is large; the geometry may be "
                  f"ill-conditioned (very shallow spot or extreme aspect ratio).")
        return self

    # ---------- surface quantities ----------
    # --- surface table -------------------------------------------------
    # x(xi) on the free surface is built ONCE on a dense uniform panel grid by
    # composite Gauss-Legendre integration, then interpolated. Integrating on a
    # fixed grid (rather than between whatever points are requested) makes
    # x_of_xi a genuine, monotone function of xi, independent of the query set.

    def _build_surface_table(self, half_width=None, n_panels=4000):
        if self.n == 0:
            self._tab_xi = None
            return
        span = float(self.xi_pre.max() - self.xi_pre.min())
        if half_width is None:
            half_width = max(20.0, 6.0 * max(span, 1.0))
        lo = float(self.xi_pre.min()) - half_width
        hi = float(self.xi_pre.max()) + half_width
        edges = np.linspace(lo, hi, n_panels + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        halves = 0.5 * np.diff(edges)
        # composite Gauss-Legendre on each panel, along the surface line Im w = 1
        q = mids[:, None] + halves[:, None] * _GL_X[None, :] + 1j
        vals = _fprime(q, self.xi_pre, self.betas, self.C)
        panel = (halves[:, None] * _GL_W[None, :] * vals).sum(axis=1)
        z = np.concatenate([[0.0 + 0j], np.cumsum(panel)])
        x = np.real(z)
        # gauge: centre of the prevertex span -> physical x = 0
        mid_pre = 0.5 * (self.xi_pre.min() + self.xi_pre.max())
        x = x - np.interp(mid_pre, edges, x)
        self._tab_xi = edges
        self._tab_x = x

    def _ensure_table(self):
        if getattr(self, "_tab_xi", None) is None and self.n > 0:
            self._build_surface_table()

    def surface_point(self, xi_vals):
        """Physical Z = x + i z on the free surface (Im w = 1)."""
        xi_vals = np.atleast_1d(np.asarray(xi_vals, float))
        if self.n == 0:
            return self.C * (xi_vals + 0j)      # affine map, surface at z = 0
        self._ensure_table()
        return np.interp(xi_vals, self._tab_xi, self._tab_x) + 0j

    def metric_on_surface(self, xi_vals):
        """M(xi) = |f'(xi + i)| on the undisturbed free surface."""
        xi_vals = np.asarray(xi_vals, float)
        if self.n == 0:
            return np.full(np.shape(xi_vals), self.C, dtype=float)
        return np.abs(_fprime(xi_vals + 1j, self.xi_pre, self.betas, self.C))

    def x_of_xi(self, xi_vals):
        """Physical x of a canonical abscissa, on the free surface."""
        return np.real(self.surface_point(xi_vals))

    def xi_of_x(self, x_vals, bracket_pad=5.0):
        """
        Canonical preimages of physical x on the free surface.

        x(xi) is strictly increasing (conformal, orientation preserving), so a
        monotone interpolation of a dense sampling is fast and robust.
        """
        x_vals = np.atleast_1d(np.asarray(x_vals, float))
        if self.n == 0:
            return x_vals / self.C
        self._ensure_table()
        # widen the table until it covers the requested physical range
        tries = 0
        while (self._tab_x[0] > x_vals.min() or
               self._tab_x[-1] < x_vals.max()):
            tries += 1
            if tries > 8:
                raise RuntimeError("could not bracket the requested physical "
                                   "range; check the geometry scale")
            span = float(self.xi_pre.max() - self.xi_pre.min())
            self._build_surface_table(
                half_width=max(20.0, 6.0 * max(span, 1.0)) * (2 ** tries))
        if not np.all(np.diff(self._tab_x) > 0):
            raise RuntimeError("surface map x(xi) is not monotone; the "
                               "parameter problem may not have converged")
        return np.interp(x_vals, self._tab_x, self._tab_xi)

    # ---------- solver-facing arrays ----------
    def build_mapping_arrays(self, x_phys, n_fine: int = 2048,
                             periodic: bool = True):
        """
        Build (xi, A1, A2, M, xiN) for the HQA_V7 solver.

        Parameters
        ----------
        x_phys : (Np,) uniform physical sample points (the solver's grid)
        n_fine : size of the uniform canonical FFT grid
        periodic : append one periodic node (Np -> Np+1), matching the
            cubic-spline convention A1 is stored with.
        """
        x_phys = np.asarray(x_phys, float)
        Np = len(x_phys)

        xiN = self.xi_of_x(x_phys)                       # non-uniform by construction

        # Uniform canonical FFT grid. It must be a *periodic* grid (endpoint
        # excluded) spanning the full canonical period, exactly like the
        # physical grid x = arange(-L/2, L/2, dx). The canonical period is the
        # image of the physical period, obtained by extrapolating one physical
        # spacing past the last sample.
        dx_phys = x_phys[1] - x_phys[0]
        xi_end = float(self.xi_of_x(np.array([x_phys[-1] + dx_phys]))[0])
        period_can = xi_end - xiN[0]
        xi = xiN[0] + (period_can / n_fine) * np.arange(n_fine)

        M = self.metric_on_surface(xi)                   # metric on the surface

        # A1: spline evaluation from physical nodes onto the fine grid.
        # The wrap node sits one physical spacing past the last sample, i.e. at
        # the end of the canonical period, and carries the value of node 0, so a
        # *periodic* cubic spline is the right interpolant (about an order of
        # magnitude more accurate here than a natural spline).
        n_nodes = Np + 1 if periodic else Np
        nodes_xi = np.concatenate([xiN, [xi_end]]) if periodic else xiN
        A1 = np.zeros((n_nodes, n_fine))
        if periodic:
            # column j of the operator: response to a unit value at node j,
            # with node Np identified with node 0 by periodicity
            for j in range(n_nodes):
                e = np.zeros(n_nodes); e[j] = 1.0
                e[-1] = e[0]                       # enforce periodic end value
                A1[j, :] = CubicSpline(nodes_xi, e, bc_type="periodic")(xi)
        else:
            for j in range(n_nodes):
                e = np.zeros(n_nodes); e[j] = 1.0
                A1[j, :] = CubicSpline(nodes_xi, e, extrapolate=True)(xi)

        # A2: fine canonical grid -> physical points
        A2 = np.zeros((n_fine, Np))
        for i in range(n_fine):
            e = np.zeros(n_fine); e[i] = 1.0
            A2[i, :] = CubicSpline(xi, e, extrapolate=True)(xiN)

        return xi, A1, A2, M, xiN


# ============================================================
# Convenience: build an HQA_V7 Pool directly
# ============================================================

def make_mapped_pool(skyline: Skyline, N: int, L: float, n_fine: int = 2048,
                     verbose: bool = False):
    """
    Build an HQA_V7 `Pool` with the conformal mapping attached.

    Returns (pool, strip_map, arrays) where arrays = (xi, A1, A2, M, xiN).
    """
    from HQA_v8 import Pool, ConversionMatrices

    smap = StripMap(skyline).solve(verbose=verbose)

    dx = L / N
    x_phys = np.arange(-L / 2, L / 2, dx)
    xi, A1, A2, M, xiN = smap.build_mapping_arrays(x_phys, n_fine=n_fine)

    pool = Pool(bottom_function=lambda x: skyline.bottom_z(x),
                L=L, H=skyline.h_far)
    pool.conversion = ConversionMatrices(M=M, A1=A1, A2=A2,
                                         x_can=xi, H_can=1.0)
    return pool, smap, (xi, A1, A2, M, xiN)
