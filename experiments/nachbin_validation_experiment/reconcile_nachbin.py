"""
Reconcile our prescribed-bounce runs with Nachbin's papers: (A1) the same
model on Nachbin's own DtN operator, (A2) a term-by-term audit of the
equations, with the candidate fixes run.

WHY THIS FILE EXISTS
--------------------
`prescribed_bounce.py` puts Nachbin's prescribed-bounce droplet (Nachbin,
Milewski & Bush, PRF 2, 034801, 2017; Correa-Neto & Nachbin, Comput. Appl.
Math. 45:234, 2026) on our Galerkin mapped pool.  It does not reproduce the
papers: the droplets walk at 3-5 cm/s and leave their cavity in ~0.3 s, where
the papers report droplets oscillating 0.02-0.3 cm inside it
(RESULTS_prescribed.md).  Two things could be responsible and this file tests
both:

  A1  the operator.  `HQA.Pool` keeps Nachbin's published DtN chain
      D = A2^T (1/M) S A1^T E as scheme="nachbin".  Every prescribed case is
      rerun on it.  The chain is linear, so it is assembled ONCE into a dense
      (N, N) matrix (checked against `pool.dton(.., "nachbin")` to 1e-14) and
      applied as one matvec: same operator, ~20x cheaper per step.
  A2  the equations.  Each term of our kick/drift and of the prescribed
      coupling is compared with Nachbin's (RESULTS_reconcile.md has the
      table).  The mismatches that are actually there are switchable
      variants of `run` (below), so each can be run on its own.

It also rebuilds Nachbin's OWN single-cavity geometry (2017, Fig. 1: cavity
L = 1 cm, h = 0.5 cm, 0.02 cm shelf; N = 128 nodes as his J = 128) with
`sc_stripmap`, measures its Faraday threshold (paper: Gamma_F ~ 6.1) and runs
his Hopf test (Fig. 1b/c: static centre bouncer at Gamma = 4.95, limit cycle at
5.0, droplet started at x = 0.45 in Fig. 9).

MODEL VARIANTS (keys of a case's `opt`)
  scheme  "galerkin" | "nachbin"         DtN operator
  fform   "2pi2" (2017 paper, default)   F = 2 pi^2 m g / (w0 Tc) sin(..):
                                          impulse per bounce = m g T_F
          "2pi"  (2026 paper, eq. (1))   F = 2 pi m g / (w0 Tc) sin(..):
                                          impulse = m g T_F / pi
  rho2    False | True                   2026 paper writes P_d = F/(rho pi R^2)
                                          AND -(1/rho) P_d in Bernoulli
  foot    "cell" (default)               top-hat integrated exactly on cells
          "node"                         Nachbin-like discrete support: P0 on
                                          every node with |x_j - X| < R
  slope   "tophat" | "point"             footprint-mean or pointwise eta_x(X)
  pscale  float                          wave-making pressure x pscale
                                          (sensitivity, not a model term)
  phase   int (steps, default 0)         contact window delayed by this many
                                          steps (400 steps = one drive period);
                                          the paper fixes contact at
                                          w0 t in [0, pi] mod 4 pi = phase 0
                                          (centred on the peak of g(t));
                                          100 = the same F(t) with a cos drive

WHAT IT FOUND (RESULTS_reconcile.md): the operator does not change trapping;
the written equations match ours term by term except a factor pi in F between
the 2017 and 2026 papers; the CONTACT PHASE decides it -- at the paper's
w0 t in [0, pi] everything escapes, delayed by 75-100 steps (0.19-0.25 drive
period) every droplet is trapped, and near phase 85 Nachbin's Hopf/oscillation
picture appears (with ~3-5x his amplitudes).

Run (separate processes, at most three at a time):
    export OPENBLAS_NUM_THREADS=1
    P=experiments/nachbin_validation_experiment/reconcile_nachbin.py
    python $P --checks                     # operator checks, impulse, amplitude/impact
    python $P --threshold three_nachbin & python $P --threshold fig1_nachbin &
    python $P --threshold fig1_galerkin & wait
    python $P --case <name> &              # see CASES; <= 3 at a time
    # A1:    n_single44 n_single47 n_single52 n_two44 n_two086
    # A2:    g_single44_2pi n_single44_2pi g_single44_nodept n_single44_paper26
    #        n_single44_paper26cell n_two44_paper26
    # Fig.1: f1{g,n}_{495,500,530}[_2pi] f1n_{495,500}_paper26 f1n_500_p{030,010,003}
    # phase: f1n_500_ph{50,65,75,85,100,150,200,300} f1n_{440..590}_ph100
    #        f1n_{440,470,495,530}_ph85 {n,g}_{single44,single47,two44}_ph100
    #        n_{single44,two44}_ph{65,75,85} n_two44_ph{80,90} n_single47_ph85
    #        g_two44_ph85 n_two44_ph85_T30 n_two44_ph85_2pi f1n_530_ph85_2pi
    #        n_two086_ph100
    python $P --report
Outputs: reconcile_<case>.npz, reconcile_thresholds.json,
         reconcile_impact.json.  Results: RESULTS_reconcile.md
"""
import argparse
import json
import os
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                       # noqa: E402
from numpy.fft import fft, fftfreq                                       # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           os.path.join(_ROOT, "mapping"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from HQA import (InitialConditions, WaveSimulation, spectral_derivative,  # noqa: E402
                 faraday_wavenumber, create_flat_pool, attach_mapping_to_pool)
import geometry as geo                                                    # noqa: E402
from prescribed_bounce import (R, RHO, G0, W0, T_F, T_C, C_DRAG, M_DROP,  # noqa: E402
                               F_AMP, P_AREA, STEPS_F, STEPS_C, SIDE, OFFSET,
                               contact_force, physical)

DT = geo.DT
THRESH_FILE = os.path.join(_HERE, "reconcile_thresholds.json")
SCRATCH_MAP = os.path.join(_HERE, "reconcile_fig1_map.npz")


# ================================================================ grids

class Grid:
    """The periodic physical grid a pool lives on."""

    def __init__(self, L, N):
        self.L, self.N = float(L), int(N)
        self.DX = self.L / self.N
        self.X = np.arange(-self.L / 2, self.L / 2, self.DX)[:self.N]
        self.KX = 2 * np.pi * fftfreq(self.N, d=self.DX)
        self.KX0 = self.KX.copy()
        self.KX0[self.N // 2] = 0.0          # Nyquist derivative dropped


def densify_nachbin(pool, N):
    """Assemble Nachbin's chain into a dense matrix and make the pool use it.
    Returns the max relative mismatch against the chain on a random vector."""
    D = np.column_stack([pool.dton(e, scheme="nachbin") for e in np.eye(N)])
    r = np.random.default_rng(1).standard_normal(N)
    err = np.abs(D @ r - pool.dton(r, scheme="nachbin")).max() / np.abs(D @ r).max()
    pool.dton = lambda phi, scheme=None, _D=D: _D @ phi      # instance override
    pool._D_dense = D
    return err


def fig1_arrays(Lc=1.0, h=0.5, shelf=0.02, Ldom=4.0, N=128, n_fine=2048):
    """Conformal-map arrays for Nachbin 2017 Fig. 1 (cached)."""
    if os.path.exists(SCRATCH_MAP):
        z = np.load(SCRATCH_MAP)
        return z["xi"], z["A1"], z["A2"], z["M"], z["xiN"]
    from sc_stripmap import Skyline, StripMap
    sky = Skyline(steps=[(-Lc / 2, h), (Lc / 2, shelf)], h_far=shelf)
    smap = StripMap(sky).solve()
    g = Grid(Ldom, N)
    xi, A1, A2, M, xiN = smap.build_mapping_arrays(g.X, n_fine=n_fine)
    np.savez_compressed(SCRATCH_MAP, xi=xi, A1=A1, A2=A2, M=M, xiN=xiN)
    return xi, A1, A2, M, xiN


def make_pool(geom, scheme):
    """(pool, grid, h_eff, cavity test, starts).  h_eff is the metric depth."""
    if geom == "three":
        pool, h = geo.build_pool(scheme=scheme)
        g = Grid(geo.L, geo.N)
        xl, xr = geo.cavity_centres(h)
        starts = {1: [xr + OFFSET], 2: [xl, xr + OFFSET]}

        def inside(x, k, nd):
            own = x > 0 if (nd == 1 or k == 1) else x < 0
            a = np.abs(x)
            return own & (a > SIDE[0]) & (a < SIDE[1])
    elif geom == "fig1":
        xi, A1, A2, M, xiN = fig1_arrays()
        g = Grid(4.0, 128)
        pool = create_flat_pool(g.L, 0.02)
        attach_mapping_to_pool(pool, M, A1, A2, xi, H_can=1.0, scheme=scheme)
        xn = np.concatenate([g.X, [g.X[0] + g.L]])
        x_of_xi = (A1 * xn[:, None]).sum(axis=0)
        o = np.argsort(x_of_xi)
        h = np.interp(g.X, x_of_xi[o], M[o])
        starts = {1: [0.45]}                  # Nachbin Fig. 9 start

        def inside(x, k, nd):
            return np.abs(x) < 0.5
    else:
        raise ValueError(geom)
    if scheme == "nachbin":
        err = densify_nachbin(pool, g.N)
        assert err < 1e-10, f"dense nachbin mismatch {err:.2e}"
    return pool, g, h, inside, starts


# ======================================================= droplet coupling

def tophat_cells(g, x_d, a=R):
    r = g.X - x_d
    r = r - g.L * np.round(r / g.L)
    lo = np.maximum(r - g.DX / 2, -a)
    hi = np.minimum(r + g.DX / 2, a)
    return np.clip(hi - lo, 0.0, None) / g.DX


def node_support(g, x_d, a=R):
    r = g.X - x_d
    r = r - g.L * np.round(r / g.L)
    return (np.abs(r) < a).astype(float)


def point_slope(g, eta, x_d):
    c = fft(eta) / g.N
    return float(np.real(np.sum(1j * g.KX0 * c * np.exp(1j * g.KX * (x_d - g.X[0])))))


DEFAULT = dict(scheme="galerkin", fform="2pi2", rho2=False, foot="cell",
               slope="tophat", pscale=1.0, geom="three", phase=0)


def run(name, nd, gamma, T, opt, save_every=20, x0=None):
    o = dict(DEFAULT, **opt)
    pool, g, h, inside, starts = make_pool(o["geom"], o["scheme"])
    fscale = 1.0 / np.pi if o["fform"] == "2pi" else 1.0
    rho_extra = 1.0 / RHO if o["rho2"] else 1.0
    wave = WaveSimulation(pool=pool, physical=physical(gamma), N=g.N,
                          init=InitialConditions(np.zeros(g.N), np.zeros(g.N)))
    x = np.array(x0 if x0 is not None else starts[nd], float)
    v = np.zeros(nd)
    n = int(round(T / DT))
    nrec = n // save_every + 1
    t_rec = np.full(nrec, np.nan)
    x_rec = np.full((nrec, nd), np.nan)
    v_rec = np.full((nrec, nd), np.nan)
    eta_max = np.full(nrec, np.nan)
    # contact-averaged slope and the speed at the end of each contact
    s_contact, v_contact = [], []
    acc = np.zeros(nd)
    accF = 0.0

    def weights(xd):
        return tophat_cells(g, xd) if o["foot"] == "cell" else node_support(g, xd)

    def forces(i):
        F = fscale * contact_force(i - o["phase"])
        if o["slope"] == "point":
            s = np.array([point_slope(g, wave.eta, xd) for xd in x])
        else:
            ex = spectral_derivative(wave.eta, g.L)
            s = np.array([(w @ ex) / w.sum() for w in map(lambda xd: tophat_cells(g, xd), x)])
        if F == 0.0:
            return F, s, None
        P = np.zeros(g.N)
        for xd in x:
            P += o["pscale"] * rho_extra * (F / P_AREA) * weights(xd)
        return F, s, P - P.mean()

    print(f"[{name}] {o}  nd = {nd}  gamma = {gamma:.4f}  T = {T}", flush=True)
    F, s, P = forces(0)
    blew = None
    j = 0
    t0 = time.time()
    for i in range(n):
        if i % save_every == 0:
            t_rec[j] = i * DT
            x_rec[j], v_rec[j] = x, v
            eta_max[j] = float(np.abs(wave.eta).max())
            j += 1
        hd = DT / 2
        wave.kick(hd, P)
        v = v + hd * (-F * s / M_DROP - C_DRAG * F * v / M_DROP)
        wave.drift(DT)
        x = x + DT * v
        x = (x + g.L / 2) % g.L - g.L / 2
        F, s, P = forces(i + 1)
        wave.kick(hd, P)
        v = (v + hd * (-F * s / M_DROP)) / (1 + hd * C_DRAG * F / M_DROP)
        if F > 0:
            acc += F * s
            accF += F
        elif accF > 0:
            s_contact.append(acc / accF)
            v_contact.append(v.copy())
            acc[:] = 0.0
            accF = 0.0
        if not np.isfinite(wave.eta).all() or not np.isfinite(x).all():
            blew = (i + 1) * DT
            print(f"[{name}] BLEW UP at t = {blew:.4f}", flush=True)
            break
        if (i + 1) % int(round(1.0 / DT)) == 0:
            print(f"[{name}] t = {(i + 1) * DT:5.2f}  x = {np.round(x, 4)}  "
                  f"eta_max = {np.abs(wave.eta).max():.3e}  "
                  f"({time.time() - t0:.0f} s wall)", flush=True)
    t_rec, x_rec, v_rec = t_rec[:j], x_rec[:j], v_rec[:j]
    ins = np.array([inside(x_rec[:, k], k, nd) for k in range(nd)]).T
    np.savez_compressed(
        os.path.join(_HERE, f"reconcile_{name}.npz"),
        name=name, nd=nd, gamma=gamma, T=T, opt=json.dumps(o),
        blew_up=np.nan if blew is None else blew, t=t_rec, x=x_rec, vx=v_rec,
        inside=ins, eta_max=eta_max[:j], s_contact=np.array(s_contact),
        v_contact=np.array(v_contact), eta_final=wave.eta, X=g.X, h=h)
    print(f"[{name}] done", flush=True)


# ============================================================ threshold

def local_threshold(pool, g, gamma_grid, xc, h_local, width=0.6, T=0.6,
                    amp=1e-4, iters=18):
    """silicone_trapping.local_threshold on an arbitrary grid: seed a packet at
    the cavity's k_F, growth of the k_F-demodulated cavity amplitude over the
    second half of T, last negative grid point, then bisection."""
    phys0 = physical(0.0)
    k_loc = faraday_wavenumber(phys0, h_local)
    X = g.X
    seed = amp * np.exp(-((X - xc) / 0.35) ** 2) * np.cos(k_loc * (X - xc))
    mask = np.abs(X - xc) < width
    carrier = np.exp(-1j * k_loc * X[mask])
    n = int(T / DT)
    half = n // 2

    def amplitude(w):
        return abs(complex(w.eta[mask] @ carrier)) * g.DX

    def growth(gamma):
        w = WaveSimulation(pool=pool, physical=physical(gamma), N=g.N,
                           init=InitialConditions(seed.copy(), np.zeros(g.N)))
        a_mid = None
        for i in range(n):
            w.step(DT)
            if i == half:
                a_mid = amplitude(w)
            if not np.isfinite(w.eta).all():
                return np.inf
        return np.log(amplitude(w) / a_mid) / (T - half * DT)

    rates = np.array([growth(gm) for gm in gamma_grid])
    print("  scan:", " ".join(f"{gm:.2f}:{r:+.2f}" for gm, r in zip(gamma_grid, rates)),
          flush=True)
    neg = np.where(rates < 0)[0]
    if neg.size == 0 or neg[-1] == len(gamma_grid) - 1:
        return float("nan"), k_loc, rates
    lo, hi = gamma_grid[neg[-1]], gamma_grid[neg[-1] + 1]
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if growth(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi), k_loc, rates


def threshold(which):
    geom, scheme = which.split("_")
    pool, g, h, _, _ = make_pool(geom, scheme)
    grid = np.arange(3.0, 9.01, 0.25)
    out = {}
    if geom == "three":
        xr = geo.cavity_centres(h)[1]
        targets = {"side": (xr, (g.X >= 0.7) & (g.X <= 2.1)),
                   "middle": (0.0, np.abs(g.X) <= 0.5)}
    else:
        targets = {"cavity": (0.0, np.abs(g.X) <= 0.5)}
    for tname, (xc, m) in targets.items():
        gc, k, rates = local_threshold(pool, g, grid, xc, float(h[m].max()))
        out[tname] = gc
        print(f"[threshold {which}] {tname}: gamma_F = {gc:.4f}  k_F = {k:.3f}",
              flush=True)
    # merge into the shared json (each process writes its own key)
    d = {}
    if os.path.exists(THRESH_FILE):
        with open(THRESH_FILE) as f:
            d = json.load(f)
    d[which] = out
    with open(THRESH_FILE, "w") as f:
        json.dump(d, f, indent=1)


def gamma_F_three_nachbin():
    with open(THRESH_FILE) as f:
        d = json.load(f)["three_nachbin"]
    return min(d.values())


# =============================================================== checks

def impact_amplitude(fscale=1.0, gamma=0.0, H=0.42, nb=1, foot="cell"):
    """Droplet HELD at x = 0 on a flat pool (L = 8, N = 256, depth H), nb
    prescribed impacts.  Returns max|eta|, max|eta_x| at the end of the last
    contact and one T_F after it, and |eta_x| contact-averaged at x = 0.4 lambda_F
    (what a droplet displaced by that much would feel)."""
    g = Grid(8.0, 256)
    pool = create_flat_pool(g.L, H)
    wave = WaveSimulation(pool=pool, physical=physical(gamma), N=g.N,
                          init=InitialConditions(np.zeros(g.N), np.zeros(g.N)))
    w = tophat_cells(g, 0.0) if foot == "cell" else node_support(g, 0.0)
    out = {}
    n = nb * STEPS_F + STEPS_F
    for i in range(n):
        F = fscale * contact_force(i) if i < nb * STEPS_F else 0.0
        F1 = fscale * contact_force(i + 1) if i + 1 < nb * STEPS_F else 0.0
        P0 = None if F == 0 else (F / P_AREA) * w - ((F / P_AREA) * w).mean()
        P1 = None if F1 == 0 else (F1 / P_AREA) * w - ((F1 / P_AREA) * w).mean()
        wave.step(DT, P0, P1)
        if i + 1 == (nb - 1) * STEPS_F + STEPS_C:
            ex = spectral_derivative(wave.eta, g.L)
            out["eta_end_contact"] = float(np.abs(wave.eta).max())
            out["slope_end_contact"] = float(np.abs(ex).max())
        if i + 1 == nb * STEPS_F:
            ex = spectral_derivative(wave.eta, g.L)
            out["eta_next_impact"] = float(np.abs(wave.eta).max())
            out["slope_next_impact"] = float(np.abs(ex).max())
    return out


def checks():
    pool, h = geo.build_pool(scheme="nachbin")
    D = np.column_stack([pool.dton(e, scheme="nachbin") for e in np.eye(geo.N)])
    pg, _ = geo.build_pool()
    Dg = pg._build_mapped_operator(geo.N)
    r = np.random.default_rng(1).standard_normal(geo.N)
    print(f"dense nachbin vs chain: {np.abs(D @ r - pool.dton(r)).max() / np.abs(D @ r).max():.1e}")
    print(f"nachbin asymmetry |D-D^T|/|D| = {np.abs(D - D.T).max() / np.abs(D).max():.3f}; "
          f"neg. eigs of sym part: {(np.linalg.eigvalsh(0.5 * (D + D.T)) < -1e-9).sum()}; "
          f"max |Im eig| = {np.abs(np.linalg.eigvals(D).imag).max():.3f}")
    print(f"||D_n - D_g||_F / ||D_g||_F = {np.linalg.norm(D - Dg) / np.linalg.norm(Dg):.3f}")
    # wave amplitude per impact, flat pool of the cavity depth
    res = {}
    # 0.8 * 4.5401 = 3.632: 0.8 of this flat pool's own threshold
    for tag, fs, gm, nb in (("2pi2_G0_1", 1.0, 0.0, 1), ("2pi_G0_1", 1 / np.pi, 0.0, 1),
                            ("2pi2_G3.63_40", 1.0, 3.632, 40),
                            ("2pi_G3.63_40", 1 / np.pi, 3.632, 40)):
        res[tag] = impact_amplitude(fs, gm, nb=nb)
        print(f"flat H = 0.42, held droplet, {tag}: {res[tag]}", flush=True)
    for xd in (0.0, 0.0156, 0.03):
        g = Grid(geo.L, geo.N)
        print(f"node support at x = {xd}: {int(node_support(g, xd).sum())} nodes -> load "
              f"{node_support(g, xd).sum() * g.DX / (2 * R):.3f} x exact")
    with open(os.path.join(_HERE, "reconcile_impact.json"), "w") as f:
        json.dump(res, f, indent=1)


# ================================================================ cases

def _cases():
    c = {}
    # A1: prescribed cases on the nachbin operator, three-cavity pool
    N_ = dict(scheme="nachbin")
    for G in (4.4, 4.7, 5.2):
        c[f"n_single{int(G * 10)}"] = (1, G, 10.0, N_)
    c["n_two44"] = (2, 4.4, 10.0, N_)
    c["n_two086"] = (2, "0.86F", 10.0, N_)
    # A2: equation variants, single droplet, right cavity, Gamma = 4.4
    c["g_single44_2pi"] = (1, 4.4, 10.0, dict(fform="2pi"))
    c["n_single44_2pi"] = (1, 4.4, 10.0, dict(scheme="nachbin", fform="2pi"))
    c["g_single44_nodept"] = (1, 4.4, 10.0, dict(foot="node", slope="point"))
    c["n_single44_paper26"] = (1, 4.4, 10.0, dict(scheme="nachbin", fform="2pi",
                                                   rho2=True, foot="node", slope="point"))
    c["n_two44_paper26"] = (2, 4.4, 10.0, dict(scheme="nachbin", fform="2pi",
                                                rho2=True, foot="node", slope="point"))
    # isolate the nodal support: paper26 with the exact cell footprint
    c["n_single44_paper26cell"] = (1, 4.4, 10.0, dict(scheme="nachbin", fform="2pi",
                                                       rho2=True, slope="point"))
    # Nachbin 2017 Fig. 1 geometry: Hopf test, start x = 0.45
    for sch in ("galerkin", "nachbin"):
        s = sch[0]
        for G in (4.95, 5.0, 5.3):
            c[f"f1{s}_{int(round(G * 100))}"] = (1, G, 10.0, dict(geom="fig1", scheme=sch))
            c[f"f1{s}_{int(round(G * 100))}_2pi"] = (1, G, 10.0, dict(geom="fig1", scheme=sch,
                                                                       fform="2pi"))
    for G in (4.95, 5.0):
        c[f"f1n_{int(round(G * 100))}_paper26"] = (1, G, 10.0, dict(
            geom="fig1", scheme="nachbin", fform="2pi", rho2=True, foot="node", slope="point"))
    # contact-phase sensitivity (paper: phase 0); 100 steps = pi/2 of drive
    for ph in (100, 200, 300):
        c[f"f1n_500_ph{ph}"] = (1, 5.0, 10.0, dict(geom="fig1", scheme="nachbin", phase=ph))
    for ph in (50, 65, 75, 85, 150):
        c[f"f1n_500_ph{ph}"] = (1, 5.0, 10.0, dict(geom="fig1", scheme="nachbin", phase=ph))
    for G in (4.4, 4.7, 5.3, 5.6, 5.9):
        c[f"f1n_{int(round(G * 100))}_ph100"] = (1, G, 10.0, dict(geom="fig1", scheme="nachbin",
                                                                  phase=100))
    # phase 100: contact over w0 t in [pi/2, 3pi/2] -- what the paper's F(t) gives if
    # the drive is g(1 + Gamma cos(w0 t)) instead of sin -- on the three-cavity pool
    for sch in ("nachbin", "galerkin"):
        s = sch[0]
        c[f"{s}_single44_ph100"] = (1, 4.4, 10.0, dict(scheme=sch, phase=100))
        c[f"{s}_single47_ph100"] = (1, 4.7, 10.0, dict(scheme=sch, phase=100))
        c[f"{s}_two44_ph100"] = (2, 4.4, 10.0, dict(scheme=sch, phase=100))
    for ph in (65, 75, 85):
        c[f"n_single44_ph{ph}"] = (1, 4.4, 10.0, dict(scheme="nachbin", phase=ph))
        c[f"n_two44_ph{ph}"] = (2, 4.4, 10.0, dict(scheme="nachbin", phase=ph))
    for G in (4.4, 4.7, 4.95, 5.3):
        c[f"f1n_{int(round(G * 100))}_ph85"] = (1, G, 10.0, dict(geom="fig1", scheme="nachbin",
                                                                 phase=85))
    c["n_single47_ph85"] = (1, 4.7, 10.0, dict(scheme="nachbin", phase=85))
    c["g_two44_ph85"] = (2, 4.4, 10.0, dict(scheme="galerkin", phase=85))
    c["n_two44_ph85_T30"] = (2, 4.4, 30.0, dict(scheme="nachbin", phase=85))
    c["n_two44_ph85_2pi"] = (2, 4.4, 10.0, dict(scheme="nachbin", phase=85, fform="2pi"))
    c["f1n_530_ph85_2pi"] = (1, 5.3, 10.0, dict(geom="fig1", scheme="nachbin", phase=85,
                                                fform="2pi"))
    for ph in (80, 90):
        c[f"n_two44_ph{ph}"] = (2, 4.4, 10.0, dict(scheme="nachbin", phase=ph))
    c["n_two086_ph100"] = (2, "0.86F", 10.0, dict(scheme="nachbin", phase=100))
    # pressure-scale sensitivity on the fig1 geometry (not a model term)
    for ps in (0.3, 0.1, 0.03):
        c[f"f1n_500_p{int(ps * 100):03d}"] = (1, 5.0, 10.0, dict(geom="fig1", scheme="nachbin",
                                                                  pscale=ps))
    return c


CASES = _cases()


# =============================================================== report

def census(name):
    p = os.path.join(_HERE, f"reconcile_{name}.npz")
    if not os.path.exists(p):
        return []
    r = np.load(p)
    nd = int(r["nd"])
    t, x, vx, ins = r["t"], r["x"], r["vx"], r["inside"]
    late = t >= 0.5 * t[-1]
    rows = []
    for k in range(nd):
        xk = x[:, k]
        out_idx = np.where(~ins[:, k])[0]
        vc = r["v_contact"][:, k] if r["v_contact"].size else np.array([np.nan])
        sc = r["s_contact"][:, k] if r["s_contact"].size else np.array([np.nan])
        rows.append(dict(
            case=name, gamma=float(r["gamma"]), drop="R" if (nd == 1 or k == 1) else "L",
            outside=1 - ins[:, k].mean(),
            exit=t[out_idx[0]] if out_idx.size else np.nan,
            xmin=xk.min(), xmax=xk.max(), osc=np.ptp(xk[late]),
            rms_v=np.sqrt(np.mean(vx[:, k] ** 2)),
            rms_v_late=np.sqrt(np.mean(vx[late, k] ** 2)),
            vmax=np.abs(vx[:, k]).max(),
            s_rms=np.sqrt(np.nanmean(sc ** 2)),
            end=xk[-1], mean_late=xk[late].mean(),
            eta_max=np.nanmax(r["eta_max"]), eta_late=np.nanmax(r["eta_max"][late]),
            blew=float(r["blew_up"]), opt=json.loads(str(r["opt"]))))
    return rows


def report():
    if os.path.exists(THRESH_FILE):
        with open(THRESH_FILE) as f:
            print("thresholds:", json.load(f))
    print(f"{'case':>20} {'G':>5} {'d':>1} {'out':>6} {'exit s':>6} {'x range':>16} "
          f"{'osc2h':>6} {'rmsv':>5} {'rmsv2h':>6} {'vmax':>5} {'s_rms':>7} "
          f"{'end x':>7} {'eta max/late':>13} blew")
    for name in CASES:
        for r in census(name):
            print(f"{r['case']:>20} {r['gamma']:5.3f} {r['drop']:>1} {r['outside']:6.1%} "
                  f"{r['exit']:6.2f} {r['xmin']:+7.3f}..{r['xmax']:+7.3f} {r['osc']:6.3f} "
                  f"{r['rms_v']:5.2f} {r['rms_v_late']:6.3f} {r['vmax']:5.2f} "
                  f"{r['s_rms']:7.4f} {r['end']:+7.3f} {r['eta_max']:6.4f}/{r['eta_late']:6.4f} "
                  f"{'no' if not np.isfinite(r['blew']) else round(r['blew'], 3)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", action="store_true")
    ap.add_argument("--threshold", choices=["three_nachbin", "fig1_nachbin",
                                            "fig1_galerkin", "three_galerkin"])
    ap.add_argument("--case", choices=list(CASES))
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.checks:
        checks()
    if a.threshold:
        threshold(a.threshold)
    if a.case:
        nd, G, T, opt = CASES[a.case]
        if G == "0.86F":
            G = 0.86 * gamma_F_three_nachbin()
        run(a.case, nd, G, T, opt)
    if a.report:
        report()
