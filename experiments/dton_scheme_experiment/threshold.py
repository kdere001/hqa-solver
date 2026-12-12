"""
E3 -- the Faraday threshold of the right side cavity, measured per scheme.

WHY THIS FILE EXISTS
--------------------
Every shaken run in this repo is set at a fraction of gamma_F, and the recorded
side-cavity value, 5.768, was measured with the matrix-free chain -- the
"nachbin" scheme -- before the galerkin operator existed.  The two operators
differ by a uniform ~2.5% in their energy form (E0: the chain divides by a
stored metric that integrates to 7.8, not L = 8), which moves every bath
frequency by ~1.3%, so the threshold need not transfer.  A comparison "at
0.80 gamma_F" is only like-for-like if each scheme is run at its OWN gamma_F.

WHY NOT `two_droplets.local_faraday_threshold` DIRECTLY
-------------------------------------------------------
It was tried first and returns its lower bracket, 0.5, for BOTH schemes,
because its growth measure is positive there (+2.07/s galerkin, +2.58/s
nachbin at gamma = 0.5).  The measure is the cavity L2 norm of eta, and that
norm is not the Faraday mode: the seed has a nonzero mean, and below threshold
the k_F packet decays at ~2 nu k_F^2 = 34/s while its long-wave residue
(undamped at k -> 0) sloshes in and out of the cavity window.  Below
threshold the measure therefore reports the sloshing, whose sign is
arbitrary, and bisection on it is not well posed.  The repo's recorded value
was in fact obtained differently (earlier two-droplet runs, not published here:
"fitted on the three clearly supercritical points").

So this file measures growth on a gamma grid with the same seed, window and
run length as `local_faraday_threshold`, recording two measures:

  l2     the repo's cavity L2 norm, unchanged.
  kF     the cavity amplitude DEMODULATED at k_F,  |sum_mask eta e^{-i k_F x}|.

The grid shows that BOTH measures are positive (~+2/s) at gamma = 0..4 and
only turn negative near gamma = 4.5: below that, what the 0.3 s window sees is
the seeded packet propagating out of the window and returning off the sills,
not parametric growth.  The threshold is therefore the zero crossing of the
SUPERCRITICAL BRANCH -- the contiguous run of positive growth at the top of
the grid, preceded by the last negative point -- which is what the repo's
"fitted on the clearly supercritical points" did.  Above gamma = 5.75 the two
measures agree to 0.01/s.

  gamma_F_l2  linear fit of l2 growth on the supercritical branch.
  gamma_F     bisection on the kF measure, bracketed INSIDE the branch's
              neighbourhood ([5, 8], where growth(5) < 0 for both schemes) so
              it cannot land on the spurious low-gamma sign change.  This is
              the value E4 uses.

Both schemes run in parallel processes.  Writes threshold.npz.  Plots nothing.

Run:  python experiments/dton_scheme_experiment/threshold.py          # ~5 min
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                       # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as c                                                        # noqa: E402
from HQA import (PhysicalParams, InitialConditions, WaveSimulation,   # noqa: E402
                    faraday_wavenumber)

GAMMA_F_RECORDED = 5.768        # walk_trajectories.GAMMA_F, old chain
SIDE = (0.7, 2.1)               # geometry.REGIONS["right cavity"]
GRID = np.concatenate([[0.0, 0.5, 1.0, 2.0, 3.0, 4.0],
                       np.arange(4.5, 8.01, 0.25)])
WIDTH, T_RUN, AMP = 0.6, 0.6, 1e-4   # local_faraday_threshold's defaults
BRACKET = (5.0, 8.0)                 # kF bisection bracket, see docstring


def setup(scheme):
    pool, heff = c.get_pool(scheme)
    m = (c.X >= SIDE[0]) & (c.X <= SIDE[1])
    h_loc = float(heff[m].max())
    xc = c.right_cavity_centre()
    phys0 = PhysicalParams(sigma=c.SIGMA, rho=1.0, nu=c.NU, g0=c.G0,
                           gamma=0.0, Omega=2 * np.pi * c.F_DRIVE)
    k_loc = faraday_wavenumber(phys0, h_loc)
    return pool, phys0, xc, h_loc, k_loc


def growth(scheme, gamma):
    """(l2 rate, kF rate) over the second half of a T_RUN run, as in
    local_faraday_threshold -- same seed, mask, window."""
    pool, phys0, xc, _, k_loc = setup(scheme)
    env = np.exp(-((c.X - xc) / 0.35) ** 2)
    seed = AMP * env * np.cos(k_loc * (c.X - xc))
    mask = np.abs(c.X - xc) < WIDTH
    carrier = np.exp(-1j * k_loc * c.X[mask])
    n = int(T_RUN / c.DT)
    half = n // 2
    w = WaveSimulation(pool=pool, physical=replace(phys0, gamma=gamma), N=c.N,
                       init=InitialConditions(seed.copy(), np.zeros(c.N)))

    def amps():
        e = w.eta[mask]
        return np.sqrt(float(e @ e) * c.DX), abs(complex(e @ carrier)) * c.DX

    a_mid = None
    for i in range(n):
        w.step(c.DT)
        if i == half:
            a_mid = amps()
        if not np.isfinite(w.eta).all():
            return np.inf, np.inf
    a_end = amps()
    span = T_RUN - half * c.DT
    return tuple(np.log(e / m) / span for e, m in zip(a_end, a_mid))


def sweep(scheme):
    rates = np.array([growth(scheme, g) for g in GRID])          # (n, 2)
    # l2: linear fit on the supercritical branch = every grid point above the
    # LAST negative one (the low-gamma positives are packet return, not growth)
    last_neg = np.where(rates[:, 0] < 0)[0].max()
    sup = np.arange(GRID.size) > last_neg
    p = np.polyfit(GRID[sup], rates[sup, 0], 1)
    gF_l2 = -p[1] / p[0]
    # kF: bisection inside the branch's neighbourhood
    lo, hi = BRACKET
    if not (growth(scheme, lo)[1] < 0 < growth(scheme, hi)[1]):
        raise RuntimeError(f"{scheme}: kF growth does not change sign on {BRACKET}")
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if growth(scheme, mid)[1] > 0:
            hi = mid
        else:
            lo = mid
    gF_kF = 0.5 * (lo + hi)
    _, _, xc, h_loc, k_loc = setup(scheme)
    return scheme, dict(rates_l2=rates[:, 0], rates_kF=rates[:, 1],
                        gamma_F_l2=gF_l2, slope_l2=p[0], n_fit=int(sup.sum()),
                        gamma_F=gF_kF, xc=xc, h_loc=h_loc, k_loc=k_loc,
                        rate_l2_at_0p5=rates[GRID == 0.5, 0][0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.parse_args()
    with ProcessPoolExecutor(2) as ex:
        res = dict(ex.map(sweep, c.SCHEMES))
    print("E3  local Faraday threshold, right side cavity, nu = 0.2")
    print(f"  growth rates (1/s), T = {T_RUN} s, second-half window:")
    print(f"  {'gamma':>6} " + " ".join(f"{s+' '+m:>14}" for s in c.SCHEMES
                                       for m in ("l2", "kF")))
    for i, g in enumerate(GRID):
        print(f"  {g:6.2f} " + " ".join(
            f"{res[s]['rates_'+m][i]:14.3f}" for s in c.SCHEMES for m in ("l2", "kF")))
    save = {"grid": GRID, "gamma_F_recorded": GAMMA_F_RECORDED}
    for s in c.SCHEMES:
        r = res[s]
        print(f"  {s:>9}: k_F = {r['k_loc']:.3f}  h = {r['h_loc']:.4f}   "
              f"gamma_F (kF bisection) = {r['gamma_F']:.4f}   "
              f"gamma_F (l2 linear fit, {r['n_fit']} pts) = {r['gamma_F_l2']:.4f}"
              f"  slope {r['slope_l2']:.2f} /s per unit gamma"
              f"   0.80 gamma_F = {0.8*r['gamma_F']:.4f}")
        for k, v in r.items():
            save[f"{s}_{k}"] = v
    g, n = res["galerkin"]["gamma_F"], res["nachbin"]["gamma_F"]
    print(f"  nachbin/galerkin - 1 = {n/g-1:+.3%}  (kF)   "
          f"{res['nachbin']['gamma_F_l2']/res['galerkin']['gamma_F_l2']-1:+.3%}"
          f"  (l2)    recorded (old chain, l2 fit) {GAMMA_F_RECORDED}")
    path = os.path.join(_HERE, "threshold.npz")
    np.savez_compressed(path, **save)
    print(f"  saved {path}")
