"""
Recover the geometry that the committed A1/A2/M conformal-map matrices actually
encode, and build the mapped pool from them.

WHY THIS FILE EXISTS
--------------------
`sc_stripmap_progress.md` and the `make_committee_animations.py` docstring both
record that the supplied matrices' geometry "was never identified", and that
`create_piecewise_pool`'s three-cavity profile "provably does not match" them
because M's plateaus are 0.02/0.04 rather than depths 0.5/3.0.

That conclusion was drawn by reading M in the CANONICAL coordinate xi, where
the three cavities are compressed into a narrow spike near xi = 0 and the
plateaus one sees (0.02, 0.04) are the outer shelf and the sills.  Mapped back
to physical x the three-cavity structure is plainly there, in the right places.

The map is recoverable from A1 itself.  A1 is (257, 2048) of cubic-spline
weights taking physical nodes to the canonical grid, and its columns are a
partition of unity (verified: all column sums = 1.0000).  So the physical point
that canonical node j came from is just the weighted mean of the physical nodes,

    x(xi_j) = sum_i A1[i, j] * x_i

and the local stretch M = dx/dxi gives the physical depth as h = H_can * M.
(The code divides by M after the canonical DtoN, which fixes M = dx/dxi: a
canonical wavenumber k_can is the physical k_can/M, so D_phys = D_can / M.)

WHAT IT GIVES, for H_can = 1.0:

    shelf, |x| > 2.1   h = 0.0200   (uniform)
    side cavities      smooth bowl, peak h = 0.4234 at x = -+1.4375
    sills, |x| ~ 0.75  h = 0.0400
    middle cavity      smooth bowl, peak h = 0.5016 at x = 0

Three cavities at the right locations, separated by real sills, mirror
symmetric.

DO NOT READ h(x) AS THE BOTTOM.  It is the free-surface metric, and it is
smooth and ratio-compressed *for the right reason*:

  * M is evaluated on the undisturbed free surface, s = 1.  Every corner of the
    polygon sits on the bottom, s = 0.  The harmonic extension across a unit of
    strip height smooths them, so M is analytic at the surface no matter how
    sharp the bottom is.  A rectangular well therefore MUST show up as a bowl.

  * A well deeper than it is wide saturates.  The surface cannot feel past
    about a well-width down, so M stops growing.  Verified by running
    `sc_stripmap.StripMap` on the drawn rectangular skyline:

        drawn middle depth   0.5     1.0     1.5     2.0     3.0
        M in the middle      0.424   0.498   0.501   0.501   0.501

    against 0.5016 from the supplied matrices -- agreement to 0.04% at the
    drawn depth of 3.0.  The sills come out 0.0400 and the shelf 0.0200, both
    to within 0.02%.

So the matrices ARE the drawn rectangular pool, and the depth ratio 1.19 is not
a mismatch: it is what the ratio 6.0 looks like after the surface metric
saturates.  (The one real discrepancy left is the side cavity, 0.4234 against
0.4572 from the drawn 0.5 -- consistent with a side depth of ~0.45.)

Consequence worth keeping in mind: with k_F ~ 9.2, k_F*h = 3.9 inside a cavity
(deep, tanh = 0.999) but only 0.37 over a sill (tanh = 0.36).  The sills are a
strong barrier at every wavelength the droplet makes.
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)                                   # repo root
for _p in (_ROOT,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from HQA import create_piecewise_pool, attach_mapping_to_pool   # noqa: E402

# ------------------------------------------------------------------ locked --
# N is LOCKED at 256 by the matrices: A1 is (257, 2048).
L, N, H_CAN = 8.0, 256, 1.0
DX = L / N                          # 0.03125
DT = 1e-3 * DX                      # 3.125e-5 s
X = np.arange(-L / 2, L / 2, DX)

# create_piecewise_pool's drawn profile, kept only so the pool object exists
# and for side-by-side comparison.  The DtoN comes from the matrices.
POOL_PARAMS = [1.2, 1.0, 1.2,       # Lw1 Lw2 Lw3   cavity widths
               0.4, 0.4,            # Ls1 Ls2       sill widths
               0.5, 3.0, 0.5]       # hw1 hw2 hw3   cavity depths (DRAWN)
RATIO_EXTRA = 40 / 21               # -> L = 4.2 * 40/21 = 8.0

# The barrier depths the matrices encode.  `create_piecewise_pool` draws these
# as zero, which disconnects the fluid layer; a strip map needs h > 0 everywhere.
H_SHELF, H_SILL = 0.02, 0.04


def rect_bottom(x=X):
    """
    The TRUE bottom: a rectangular skyline.  This is the geometry; the smooth
    `recovered_depth` bowl is the free-surface metric of this same pool, not a
    different pool.  Figures should draw THIS as the bottom.
    """
    x = np.asarray(x, float)
    a = np.abs(x)                       # test on |x|, so the profile is an
    h = np.full(x.shape, H_SHELF)       # exact mirror even where a node lands
    hw1, hw2, hw3 = POOL_PARAMS[5:]     # on a wall (x = +-0.5 does)
    h[(a >= 0.9) & (a < 2.1)] = hw1
    h[x >= 0.9] = hw3                   # keep hw1 != hw3 expressible
    h[x >= 2.1] = H_SHELF
    h[(a >= 0.5) & (a < 0.9)] = H_SILL
    h[a < 0.5] = hw2
    return h


# The exact discrete mirror.  X is not a symmetric array, but x_{N-i} = -x_i
# exactly, so this index map is an exact reflection -- never interpolate.
MIRROR = (N - np.arange(N)) % N
assert np.allclose(X[MIRROR][1:], -X[1:]), "mirror index map is wrong"


def _matrix_path(name):
    return os.path.join(_ROOT, name)


def load_matrices():
    """M, A1, A2, xi as committed at the repo root."""
    return (np.loadtxt(_matrix_path("M.txt")),
            np.loadtxt(_matrix_path("A1.txt")),
            np.loadtxt(_matrix_path("A2.txt")),
            np.loadtxt(_matrix_path("xi.txt")))


def recovered_depth(M, A1, xi):
    """
    The effective depth profile h(x) = H_can * M(x) that the matrices encode,
    resampled onto the physical grid X.
    """
    xn = np.concatenate([X, [X[0] + L]])            # 257th node is the wrap
    x_of_xi = (A1 * xn[:, None]).sum(axis=0)        # columns are unit-sum
    order = np.argsort(x_of_xi)
    return H_CAN * np.interp(X, x_of_xi[order], M[order])


def cavity_centres(h):
    """
    The deepest point of each side cavity, from the recovered profile rather
    than from the drawing.  Returns (x_left, x_right) snapped to grid nodes.
    """
    out = []
    for lo, hi in ((-2.2, -0.6), (0.6, 2.2)):
        m = (X >= lo) & (X <= hi)
        out.append(float(X[m][np.argmax(h[m])]))
    return tuple(out)


def build_pool(scheme="galerkin"):
    """The mapped pool: drawn bottom for plotting, matrices for the DtoN."""
    M, A1, A2, xi = load_matrices()
    pool = create_piecewise_pool(POOL_PARAMS, ratio_extra=RATIO_EXTRA)
    attach_mapping_to_pool(pool, M, A1, A2, xi, H_can=H_CAN, scheme=scheme)
    return pool, recovered_depth(M, A1, xi)


# Regions, from the recovered profile.  Used for the barrier-transmission test.
REGIONS = {
    "left cavity":  (-2.1, -0.7),
    "left sill":    (-0.7, -0.5),
    "middle cavity": (-0.5, 0.5),
    "right sill":   (0.5, 0.7),
    "right cavity": (0.7, 2.1),
}


if __name__ == "__main__":
    pool, h = build_pool()
    xl, xr = cavity_centres(h)
    print(__doc__)
    print(f"recovered cavity floors: x = {xl:+.4f}, {xr:+.4f}   "
          f"(drawn centres -+1.5)")
    print(f"mirror symmetry of h(x): max|h(x)-h(-x)| = "
          f"{np.abs(h - h[MIRROR]).max():.2e}")
    print()
    print(f"  {'region':>14} {'h mean':>8} {'h max':>8}")
    for name, (lo, hi) in REGIONS.items():
        m = (X >= lo) & (X <= hi)
        print(f"  {name:>14} {h[m].mean():>8.4f} {h[m].max():>8.4f}")
