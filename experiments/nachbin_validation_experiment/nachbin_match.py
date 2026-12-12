"""
Phase 0 and Phase 1 of PLAN_nachbin_match.md: Nachbin's prescribed-bounce model
in our solver, with

  * Gamma given as a fraction of THE OPERATOR'S OWN Faraday threshold
    ("0.87F"), so the nachbin chain (Gamma_F 5.044) and Galerkin (5.420) are
    compared at the same supercriticality.  Nachbin's Gamma = 4.4 is 0.872 of
    his operator's threshold; his single-cavity 4.95 / 5.0 are 0.811 / 0.820 of
    his 6.1.
  * paper starting positions:
      start="centre"  three cavities: cavity floor centres, right drop +0.02
      start="paper"   three cavities: x = -1.1 / +1.1 (+0.02), the inner end of
                      each side cavity (2026 text, Fig. 3); fig1: x = 0.45
                      (2017 Fig. 9).  The +0.02 breaks the mirror symmetry,
                      as in all our earlier runs.
  * an optional absorbing layer ("sponge") at the domain ends only, acting on
    eta and phi minus their domain means (so the uniform level a pressed bath
    carries is not destroyed):  sigma(x) = SMAX sin^2 ramp from |x| = L/2 - 1.0
    over 0.6 cm, flat to the end.  Never inside cavities or barriers.
  * wave probes (eta at fixed nodes, 40 samples per T_F) and one eta snapshot
    per T_F, for the edge analysis.
  * the Fig. 1 cavity at N = 128 (his J) or 256 (resolution check).

Everything else is reconcile_nachbin.run: c = 0.01, nu = 0.16, T_c = T_F/4,
load F/(pi R^2) on |x - X| < R integrated on cells, 2017 force amplitude unless
fform="2pi", contact window delayed by `phase` steps (400 per drive period).

Usage (one process per run, OPENBLAS_NUM_THREADS=1):
  python nachbin_match.py --run --nd 2 --gamma 0.87F --geom three --scheme nachbin \
         --phase 85 --start centre --T 30 [--sponge] [--N 256] [--tag x]
  python nachbin_match.py --threshold --geom three --scheme galerkin [--sponge] [--N 256]
  python nachbin_match.py --edges NAME          # band amplitudes at the probes
  python nachbin_match.py --compare NAME_A NAME_B
Outputs: nachbin_match/<name>.npz, nachbin_match/thresholds.json
"""
import argparse
import json
import os
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                         # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           os.path.join(_ROOT, "mapping"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from HQA import (InitialConditions, WaveSimulation, spectral_derivative,    # noqa: E402
                 faraday_wavenumber, create_flat_pool, attach_mapping_to_pool)
import geometry as geo                                                      # noqa: E402
from reconcile_nachbin import (Grid, densify_nachbin, tophat_cells,         # noqa: E402
                               node_support, point_slope, DT, R, RHO, M_DROP,
                               C_DRAG, P_AREA, STEPS_F, SIDE, OFFSET,
                               contact_force, physical)

OUT = os.path.join(_HERE, "nachbin_match")
os.makedirs(OUT, exist_ok=True)
THRESH = os.path.join(OUT, "thresholds.json")

# Faraday thresholds measured earlier (silicone_thresholds.json,
# reconcile_thresholds.json): the lower of the cavities for the three-cavity pool.
GAMMA_F = {("three", "galerkin", 256): 5.4199, ("three", "nachbin", 256): 5.0444,
           ("fig1", "galerkin", 128): 6.0304, ("fig1", "nachbin", 128): 6.0360}
SMAX = 100.0          # 1/s, sponge damping rate in the flat part
F_FARADAY = 40.0      # Hz


def gamma_F(geom, scheme, N, sponge=False):
    key = f"{geom}_{scheme}_N{N}" + ("_sponge" if sponge else "")
    if os.path.exists(THRESH):
        with open(THRESH) as f:
            d = json.load(f)
        if key in d:
            return min(d[key].values())
    if (geom, scheme, N) in GAMMA_F:
        return GAMMA_F[(geom, scheme, N)]
    raise KeyError(f"no Gamma_F for {key}: run --threshold first")


# ================================================================ waves

class SpongeWave(WaveSimulation):
    """WaveSimulation with an optional end-of-domain absorbing layer, applied
    after each drift as exp(-sigma dt) on the deviations from the domain mean."""

    def set_sponge(self, fac):
        self._fac = fac

    def drift(self, dt):
        phi_z = super().drift(dt)
        fac = getattr(self, "_fac", None)
        if fac is not None:
            me, mp = self.eta.mean(), self.phi.mean()
            self.eta = me + (self.eta - me) * fac
            self.phi = mp + (self.phi - mp) * fac
        return phi_z


def sponge_profile(g):
    a = np.abs(g.X)
    x0 = g.L / 2 - 1.0
    s = np.clip((a - x0) / 0.6, 0.0, 1.0)
    return SMAX * np.sin(0.5 * np.pi * s) ** 2


def make_wave(pool, g, gamma, sponge, eta0=None):
    w = SpongeWave(pool=pool, physical=physical(gamma), N=g.N,
                   init=InitialConditions(np.zeros(g.N) if eta0 is None else eta0,
                                          np.zeros(g.N)))
    if sponge:
        w.set_sponge(np.exp(-sponge_profile(g) * DT))
    return w


def fig1_arrays(N, Lc=1.0, h=0.5, shelf=0.02, Ldom=4.0, n_fine=2048):
    path = (os.path.join(_HERE, "reconcile_fig1_map.npz") if N == 128
            else os.path.join(OUT, f"fig1_map_N{N}.npz"))
    if os.path.exists(path):
        z = np.load(path)
        return z["xi"], z["A1"], z["A2"], z["M"], z["xiN"]
    from sc_stripmap import Skyline, StripMap
    smap = StripMap(Skyline(steps=[(-Lc / 2, h), (Lc / 2, shelf)], h_far=shelf)).solve()
    xi, A1, A2, M, xiN = smap.build_mapping_arrays(Grid(Ldom, N).X, n_fine=n_fine)
    np.savez_compressed(path, xi=xi, A1=A1, A2=A2, M=M, xiN=xiN)
    return xi, A1, A2, M, xiN


def make_pool(geom, scheme, N):
    """(pool, grid, h, inside(x, k, nd), starts{start: {nd: [x...]}}, probes)."""
    if geom == "three":
        assert N == 256, "the three-cavity matrices exist only at N = 256"
        pool, h = geo.build_pool(scheme=scheme)
        g = Grid(geo.L, geo.N)
        xl, xr = geo.cavity_centres(h)
        starts = {"centre": {1: [xr + OFFSET], 2: [xl, xr + OFFSET]},
                  "paper": {1: [1.1 + OFFSET], 2: [-1.1, 1.1 + OFFSET]}}
        probes = {"Lcav": xl, "mid": 0.0, "Rcav": xr, "shelf+2.5": 2.5,
                  "shelf+3.0": 3.0, "end+3.9": 3.9, "shelf-2.5": -2.5, "end-3.9": -3.9}

        def inside(x, k, nd):
            own = x > 0 if (nd == 1 or k == 1) else x < 0
            a = np.abs(x)
            return own & (a > SIDE[0]) & (a < SIDE[1])
    elif geom == "fig1":
        xi, A1, A2, M, xiN = fig1_arrays(N)
        g = Grid(4.0, N)
        pool = create_flat_pool(g.L, 0.02)
        attach_mapping_to_pool(pool, M, A1, A2, xi, H_can=1.0, scheme=scheme)
        xn = np.concatenate([g.X, [g.X[0] + g.L]])
        x_of_xi = (A1 * xn[:, None]).sum(axis=0)
        o = np.argsort(x_of_xi)
        h = np.interp(g.X, x_of_xi[o], M[o])
        starts = {"centre": {1: [OFFSET]}, "paper": {1: [0.45]}}
        probes = {"cav": 0.0, "shelf+1.0": 1.0, "end+1.9": 1.9, "shelf-1.0": -1.0}

        def inside(x, k, nd):
            return np.abs(x) < 0.5
    else:
        raise ValueError(geom)
    if scheme == "nachbin":
        err = densify_nachbin(pool, g.N)
        assert err < 1e-10, f"dense nachbin mismatch {err:.2e}"
    return pool, g, h, inside, starts, probes


# ================================================================== run

def case_name(a):
    s = (f"{a.geom}_{a.scheme[0]}_N{a.N}_nd{a.nd}_G{a.gamma}_ph{a.phase}_{a.fform}"
         f"_{a.start}_T{a.T:g}" + ("_sp" if a.sponge else "")
         + (f"_dp{a.dphase}" if a.dphase else "") + (f"_{a.tag}" if a.tag else ""))
    return s.replace(".", "p")


def run(a, save_every=20):
    name = case_name(a)
    pool, g, h, inside, starts, probes = make_pool(a.geom, a.scheme, a.N)
    if str(a.gamma).endswith("F"):
        gF = gamma_F(a.geom, a.scheme, a.N)
        gamma = float(a.gamma[:-1]) * gF
    else:
        gamma = float(a.gamma)
        try:
            gF = gamma_F(a.geom, a.scheme, a.N)
        except KeyError:
            gF = float("nan")
    fscale = 1.0 / np.pi if a.fform == "2pi" else 1.0
    wave = make_wave(pool, g, gamma, a.sponge)
    nd = a.nd
    x = np.array(a.x0 if a.x0 else starts[a.start][nd], float)
    assert x.size == nd, "--x0 needs one position per drop"
    # contact-phase delay per drop (steps; 400 per drive period, 800 per T_F):
    # drop 1 (right) bounces dphase steps after drop 0
    delay = np.array([a.phase + (a.dphase if k == 1 else 0) for k in range(nd)])
    v = np.zeros(nd)
    pidx = {k: int(np.argmin(np.abs(g.X - xp))) for k, xp in probes.items()}
    n = int(round(a.T / DT))
    nrec = n // save_every + 1
    t_rec = np.full(nrec, np.nan)
    x_rec = np.full((nrec, nd), np.nan)
    v_rec = np.full((nrec, nd), np.nan)
    p_rec = np.full((nrec, len(pidx)), np.nan)
    snaps = []

    def forces(i):
        F = fscale * np.array([contact_force(i - dk) for dk in delay])
        if a.slope == "point":
            s = np.array([point_slope(g, wave.eta, xd) for xd in x])
        else:
            ex = spectral_derivative(wave.eta, g.L)
            s = np.array([(w @ ex) / w.sum() for w in (tophat_cells(g, xd) for xd in x)])
        if not F.any():
            return F, s, None
        P = np.zeros(g.N)
        for Fk, xd in zip(F, x):
            if Fk:
                P += (Fk / P_AREA) * (tophat_cells(g, xd) if a.foot == "cell" else node_support(g, xd))
        return F, s, P - P.mean()

    print(f"[{name}] gamma = {gamma:.4f} = {gamma / gF:.3f} Gamma_F ({gF:.4f})  "
          f"x0 = {x}  sponge = {a.sponge}", flush=True)
    F, s, P = forces(0)
    blew, j, t0 = None, 0, time.time()
    pk = list(pidx.values())
    for i in range(n):
        if i % save_every == 0:
            t_rec[j] = i * DT
            x_rec[j], v_rec[j] = x, v
            p_rec[j] = wave.eta[pk]
            j += 1
        if i % STEPS_F == 0:
            snaps.append(wave.eta.copy())
        hd = DT / 2
        wave.kick(hd, P)
        v = v + hd * (-F * s / M_DROP - C_DRAG * F * v / M_DROP)
        wave.drift(DT)
        x = x + DT * v
        x = (x + g.L / 2) % g.L - g.L / 2
        F, s, P = forces(i + 1)
        wave.kick(hd, P)
        v = (v + hd * (-F * s / M_DROP)) / (1 + hd * C_DRAG * F / M_DROP)
        if not np.isfinite(wave.eta).all() or not np.isfinite(x).all():
            blew = (i + 1) * DT
            print(f"[{name}] BLEW UP at t = {blew:.4f}", flush=True)
            break
        if (i + 1) % int(round(1.0 / DT)) == 0:
            print(f"[{name}] t = {(i + 1) * DT:5.2f}  x = {np.round(x, 4)}  "
                  f"eta_max = {np.abs(wave.eta).max():.3e}  ({time.time() - t0:.0f} s wall)",
                  flush=True)
    t_rec, x_rec, v_rec, p_rec = t_rec[:j], x_rec[:j], v_rec[:j], p_rec[:j]
    ins = np.array([inside(x_rec[:, k], k, nd) for k in range(nd)]).T
    np.savez_compressed(
        os.path.join(OUT, f"{name}.npz"), name=name, args=json.dumps(vars(a)), gamma=gamma,
        gamma_F=gF, blew_up=np.nan if blew is None else blew, t=t_rec, x=x_rec, vx=v_rec,
        inside=ins, probes=p_rec, probe_names=np.array(list(pidx)),
        probe_x=g.X[pk], snaps=np.array(snaps), X=g.X, h=h,
        sponge=sponge_profile(g) if a.sponge else np.zeros(g.N), wall=time.time() - t0)
    print(f"[{name}] done in {time.time() - t0:.0f} s", flush=True)


# ============================================================ threshold

def threshold(a, width=0.6, T=0.6, amp=1e-4, iters=18):
    """reconcile_nachbin.local_threshold, with the sponge option and any N."""
    pool, g, h, _, _, _ = make_pool(a.geom, a.scheme, a.N)
    if a.geom == "three":
        xr = geo.cavity_centres(h)[1]
        targets = {"side": (xr, (g.X >= 0.7) & (g.X <= 2.1)), "middle": (0.0, np.abs(g.X) <= 0.5)}
    else:
        targets = {"cavity": (0.0, np.abs(g.X) <= 0.5)}
    n = int(T / DT)
    half = n // 2
    out = {}
    for tname, (xc, m) in targets.items():
        k_loc = faraday_wavenumber(physical(0.0), float(h[m].max()))
        seed = amp * np.exp(-((g.X - xc) / 0.35) ** 2) * np.cos(k_loc * (g.X - xc))
        mask = np.abs(g.X - xc) < width
        carrier = np.exp(-1j * k_loc * g.X[mask])

        def growth(gm):
            w = make_wave(pool, g, gm, a.sponge, eta0=seed.copy())
            a_mid = None
            for i in range(n):
                w.step(DT)
                if i == half:
                    a_mid = abs(complex(w.eta[mask] @ carrier))
                if not np.isfinite(w.eta).all():
                    return np.inf
            return np.log(abs(complex(w.eta[mask] @ carrier)) / a_mid) / (T - half * DT)

        grid = np.arange(4.0, 7.51, 0.25)
        rates = np.array([growth(gm) for gm in grid])
        neg = np.where(rates < 0)[0]
        if neg.size == 0 or neg[-1] == len(grid) - 1:
            out[tname] = float("nan")
            continue
        lo, hi = grid[neg[-1]], grid[neg[-1] + 1]
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if growth(mid) > 0 else (mid, hi)
        out[tname] = 0.5 * (lo + hi)
        print(f"[threshold {a.geom} {a.scheme} N{a.N} sponge={a.sponge}] {tname}: "
              f"{out[tname]:.4f}", flush=True)
    key = f"{a.geom}_{a.scheme}_N{a.N}" + ("_sponge" if a.sponge else "")
    d = {}
    if os.path.exists(THRESH):
        with open(THRESH) as f:
            d = json.load(f)
    d[key] = out
    with open(THRESH, "w") as f:
        json.dump(d, f, indent=1)


# ============================================================= analysis

def load(name):
    return np.load(os.path.join(OUT, f"{name}.npz") if not name.endswith(".npz") else name)


def band_amps(t, y, bands):
    """Amplitude (peak) of y in each frequency band, over the series given."""
    y = y - y.mean()
    n = len(y)
    win = np.hanning(n)
    Y = np.fft.rfft(y * win) * 2 / win.sum()
    f = np.fft.rfftfreq(n, d=t[1] - t[0])
    return {b: float(np.sqrt(np.sum(np.abs(Y[(f >= lo) & (f < hi)]) ** 2)))
            for b, (lo, hi) in bands.items()}


def edges(name):
    r = load(name)
    t, P = r["t"], r["probes"]
    late = t >= 0.5 * t[-1]
    bands = {"slow <5 Hz": (0.0, 5.0), "Faraday 35-45": (35.0, 45.0),
             "drive 75-85": (75.0, 85.0)}
    print(f"{name}: late half, eta at probes (cm)")
    print(f"{'probe':>10} {'x':>7} {'mean':>10} " + " ".join(f"{b:>14}" for b in bands))
    for k, pn in enumerate(r["probe_names"]):
        y = P[late, k]
        amps = band_amps(t[late], y, bands)
        print(f"{pn:>10} {r['probe_x'][k]:+7.3f} {y.mean():+10.2e} "
              + " ".join(f"{amps[b]:14.2e}" for b in bands))


def compare(na, nb):
    a, b = load(na), load(nb)
    n = min(len(a["t"]), len(b["t"]))
    d = np.abs(a["x"][:n] - b["x"][:n])
    t = a["t"][:n]
    for T in (5, 10, 20, 30, 60, 100):
        m = t <= T
        if m.any() and t[-1] >= T * 0.999:
            print(f"  max|dx| up to t = {T:>3} s: {d[m].max():.2e} cm")
    print(f"  final x: {a['x'][n - 1]} vs {b['x'][n - 1]}")


def summary(name):
    r = load(name)
    t, x, v = r["t"], r["x"], r["vx"]
    late = t >= 0.5 * t[-1]
    a = json.loads(str(r["args"]))
    out = []
    for k in range(x.shape[1]):
        xk = x[late, k]
        # period from zero crossings of x - mean on the late half
        y = xk - xk.mean()
        zc = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
        per = np.diff(t[late][zc]).mean() / 0.025 if zc.size > 2 else np.nan
        out.append(dict(drop=k, inside=float(r["inside"][:, k].mean()), xmean=float(xk.mean()),
                        ptp=float(np.ptp(xk)), vrms=float(np.sqrt(np.mean(v[late, k] ** 2))),
                        period_TF=per))
    return a, float(r["gamma"]), float(r["gamma_F"]), out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--threshold", action="store_true")
    ap.add_argument("--edges")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--summary", nargs="+")
    ap.add_argument("--nd", type=int, default=2)
    ap.add_argument("--gamma", default="0.87F")
    ap.add_argument("--geom", default="three", choices=["three", "fig1"])
    ap.add_argument("--scheme", default="galerkin", choices=["galerkin", "nachbin"])
    ap.add_argument("--phase", type=int, default=0)
    ap.add_argument("--fform", default="2pi2", choices=["2pi2", "2pi"])
    ap.add_argument("--foot", default="cell", choices=["cell", "node"])
    ap.add_argument("--slope", default="tophat", choices=["tophat", "point"])
    ap.add_argument("--start", default="centre", choices=["centre", "paper"])
    ap.add_argument("--T", type=float, default=30.0)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--sponge", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--dphase", type=int, default=0,
                    help="extra contact delay of drop 1 (steps; 400 = one drive period = parity flip)")
    ap.add_argument("--x0", type=float, nargs="+", help="override start positions (use with --tag)")
    a = ap.parse_args()
    if a.run:
        run(a)
    if a.threshold:
        threshold(a)
    if a.edges:
        edges(a.edges)
    if a.compare:
        compare(*a.compare)
    if a.summary:
        for nm in a.summary:
            args, gm, gF, rows = summary(nm)
            for r_ in rows:
                print(f"{nm:>60} G/GF={gm / gF:.3f} drop{r_['drop']} in={r_['inside']:.0%} "
                      f"xmean={r_['xmean']:+.3f} ptp={r_['ptp']:.3f} vrms={r_['vrms']:.3f} "
                      f"P={r_['period_TF']:.1f}TF")
