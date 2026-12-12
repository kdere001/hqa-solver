"""
E4 -- does the scheme change what one shaken droplet DOES?

WHY THIS FILE EXISTS
--------------------
E0-E2 establish which operator is a Hamiltonian discretisation.  That is a
statement about structure; it does not say whether the physics anyone would
report changes.  This file asks the practical question: one droplet in the
right side cavity, shaken at 0.80 of EACH scheme's OWN Faraday threshold (E3),
viscous (nu = 0.2) and with air drag -- the conditions of every shaken run in
the repo.

Three starts:
    floor    at rest at the cavity floor x = +1.4375.  NOT a mirror point of
             the pool (only x = 0 is), so its drift is driven by the cavity's
             own asymmetry, not by round-off: a deterministic start, not a
             null control.
    offset   at rest, 0.05 cm off the floor.
    kick     at the floor with vx0 = 0.1 cm/s.

Each is run at dt and dt/2 for BOTH schemes.  Trajectories of a bouncing
droplet decorrelate within a second or two, so a path-by-path comparison would
measure chaos, not the operator.  What is compared is STATISTICS over time
windows -- apex height, impacts per drive period, eta_max, time outside the
cavity, net drift, rms vx -- and a scheme effect is called real only if the
gap BETWEEN schemes is much larger than each scheme's own dt -> dt/2 spread,
which is the size of a perturbation that carries no physics at all.

The contact spring k is the galerkin one for both schemes (common.py), so only
the operator differs.

Writes dynamics.npz (per-run statistics and subsampled traces).  Plots nothing.

Run:  python experiments/dton_scheme_experiment/threshold.py               # first: gamma_F
      python experiments/dton_scheme_experiment/dynamics.py --T 10         # ~15 min, 6 procs
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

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
from mode_classifier import classify                                     # noqa: E402

GAMMA_FRAC = 0.80
CAVITY = (0.9, 2.1)            # the DRAWN right side cavity walls, as in
                               # walk_trajectories.summarise
STARTS = {
    # name      dx from floor   vx0
    "floor":   (0.00,           0.0),
    "offset":  (0.05,           0.0),
    "kick":    (0.00,           0.1),
}
WINDOWS = ((0.0, 1.0), (1.0, 3.0), (3.0, 6.0), (6.0, 10.0))
SAMPLE_DT = 10 * c.DT          # stored-trace interval, same for every dt
E_EVERY_DT = 40 * c.DT         # energy/mass interval (energy is expensive)


def gamma_for(scheme):
    p = os.path.join(_HERE, "threshold.npz")
    if not os.path.exists(p):
        raise SystemExit("run threshold.py first: E4 needs each scheme's gamma_F")
    return GAMMA_FRAC * float(np.load(p)[f"{scheme}_gamma_F"])


# ============================================================== statistics

def flights(tt, y, contact):
    """(take-off time, apex height above the undisturbed surface) per flight."""
    cc = contact.astype(int)
    ends = np.where(np.diff(cc) == -1)[0] + 1        # contact -> air
    starts = np.where(np.diff(cc) == 1)[0] + 1       # air -> contact
    out_t, out_h = [], []
    for a in ends:
        nxt = starts[starts > a]
        if nxt.size == 0:
            break
        b = nxt[0]
        out_t.append(tt[a])
        out_h.append(float(np.max(y[a:b]) - c.R_DROP))
    return np.array(out_t), np.array(out_h)


def statistics(tt, x, vx, y, contact, t_e, eta_max, T):
    """Every scalar statistic E4 compares, from one run's per-step record."""
    xu = c.unwrap_x(x)
    imp = tt[1:][contact[1:] & ~contact[:-1]]
    ft, ap = flights(tt, y, contact)
    s = {}
    s["net_drift"] = float(xu[-1] - xu[0])
    s["rms_vx"] = float(np.sqrt(np.mean(vx ** 2)))
    s["frac_outside"] = float(np.mean((xu < CAVITY[0]) | (xu > CAVITY[1])))
    s["x_min"], s["x_max"] = float(xu.min()), float(xu.max())
    s["n_impacts"] = int(imp.size)
    s["contact_frac"] = float(contact.mean())
    lab, info = classify(imp, c.F_DRIVE)
    s["mode"] = lab
    s["ratio_all"] = float(info.get("ratio", np.nan))
    for lo, hi in WINDOWS:
        if hi > T + 1e-9:
            continue
        w = f"{lo:g}-{hi:g}"
        mi = (imp >= lo) & (imp < hi)
        s[f"imp_per_period_{w}"] = float(mi.sum() / ((hi - lo) * c.F_DRIVE))
        ma = (ft >= lo) & (ft < hi)
        s[f"apex_median_{w}"] = float(np.median(ap[ma])) if ma.any() else np.nan
        s[f"apex_max_{w}"] = float(ap[ma].max()) if ma.any() else np.nan
        me = (t_e >= lo) & (t_e < hi)
        s[f"eta_max_{w}"] = float(np.nanmax(eta_max[me])) if me.any() else np.nan
        mt = (tt >= lo) & (tt < hi)
        s[f"rms_vx_{w}"] = float(np.sqrt(np.mean(vx[mt] ** 2)))
    return s, imp, ft, ap


# =================================================================== worker

def case(args):
    scheme, start, div, T = args
    dt = c.DT / div
    gamma = gamma_for(scheme)
    dx0, vx0 = STARTS[start]
    x0 = c.right_cavity_centre() + dx0
    wave, drops = c.build(scheme, gamma=gamma, x0=x0, vx0=vx0)
    label = f"{scheme} {start} dt/{div}"
    r = c.integrate(wave, drops, T, dt, every=int(round(E_EVERY_DT / dt)),
                    progress=int(round(2.0 / dt)), label=label)
    n_ok = int(np.isfinite(r["x"]).sum())
    sl = slice(0, n_ok)
    tt, x, vx, y, con = (r["tt"][sl], r["x"][sl], r["vx"][sl], r["y"][sl],
                         r["contact"][sl])
    st, imp, ft, ap = statistics(tt, x, vx, y, con, r["t"], r["eta_max"], T)
    st["blew_up"] = float(r["blew_up"])
    st["gamma"] = gamma
    sub = int(round(SAMPLE_DT / dt))
    trace = {"t": tt[::sub], "x": c.unwrap_x(x)[::sub], "vx": vx[::sub],
             "y": y[::sub], "t_e": r["t"], "E": r["E"], "mass": r["mass"],
             "eta_max": r["eta_max"], "impacts": imp, "flight_t": ft,
             "apex": ap}
    return (scheme, start, div), st, trace


# ================================================================ reporting

KEYS = ["net_drift", "rms_vx", "frac_outside", "contact_frac", "ratio_all"]


def report(stats, T):
    wins = [f"{lo:g}-{hi:g}" for lo, hi in WINDOWS if hi <= T + 1e-9]
    keys = list(KEYS)
    for w in wins[1:]:                               # skip the 0-1 s transient
        keys += [f"apex_median_{w}", f"apex_max_{w}", f"imp_per_period_{w}",
                 f"eta_max_{w}", f"rms_vx_{w}"]
    for start in STARTS:
        print(f"\n  start = {start}")
        for s in c.SCHEMES:
            for d in (1, 2):
                st = stats[(s, start, d)]
                print(f"    {s:>9} dt/{d}: mode {st['mode']:>8}  "
                      f"impacts {st['n_impacts']:5d}  ratio {st['ratio_all']:.3f}"
                      f"  drift {st['net_drift']:+.4f} cm  rms vx "
                      f"{st['rms_vx']:.4f}  outside {st['frac_outside']:.1%}  "
                      f"x in [{st['x_min']:+.3f}, {st['x_max']:+.3f}]"
                      f"{'  BLEW UP' if np.isfinite(st['blew_up']) else ''}")
        print(f"    {'statistic':>26} {'gal dt':>10} {'gal dt/2':>10} "
              f"{'nach dt':>10} {'nach dt/2':>10} {'gap/spread':>10}")
        for k in keys:
            v = [stats[(s, start, d)].get(k, np.nan)
                 for s in c.SCHEMES for d in (1, 2)]
            print(f"    {k:>26} " + " ".join(f"{u:10.4g}" for u in v)
                  + f" {gap_over_spread(v):10.2f}")


def gap_over_spread(v):
    """|mean_gal - mean_nach| / max(own dt spreads).  >> 1: a scheme effect."""
    g1, g2, n1, n2 = v
    spread = max(abs(g1 - g2), abs(n1 - n2))
    gap = abs(0.5 * (g1 + g2) - 0.5 * (n1 + n2))
    return gap / spread if spread > 0 else np.inf


def pooled(stats, T):
    """Per scheme, the six runs (3 starts x 2 dt) as one ensemble."""
    wins = [f"{lo:g}-{hi:g}" for lo, hi in WINDOWS if hi <= T + 1e-9][1:]
    keys = list(KEYS) + [f"{p}_{w}" for w in wins
                         for p in ("apex_median", "imp_per_period", "eta_max")]
    print("\n  pooled over 3 starts x 2 dt (mean, [min, max]):")
    out = {}
    for k in keys:
        row = []
        for s in c.SCHEMES:
            v = np.array([stats[(s, st, d)].get(k, np.nan)
                          for st in STARTS for d in (1, 2)], float)
            out[f"pooled_{s}_{k}"] = v
            row.append(f"{np.nanmean(v):10.4g} [{np.nanmin(v):9.4g},{np.nanmax(v):9.4g}]")
        print(f"    {k:>26}  gal {row[0]}   nach {row[1]}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()

    cases = [(s, st, d, a.T) for s in c.SCHEMES for st in STARTS for d in (1, 2)]
    # longest first, so the pool is not left waiting on one nachbin dt/2 run
    cases.sort(key=lambda q: -(3 if q[0] == "nachbin" else 1) * q[2])
    for s in c.SCHEMES:
        print(f"{s}: gamma = {gamma_for(s):.4f} = {GAMMA_FRAC} gamma_F")
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(case, cases))
    stats = {k: st for k, st, _ in res}
    print(f"\nE4  one droplet, right cavity, {GAMMA_FRAC} x own gamma_F, "
          f"nu = {c.NU}, air drag, T = {a.T} s")
    report(stats, a.T)
    save = pooled(stats, a.T)
    for (s, st, d), stt, tr in res:
        tag = f"{s}_{st}_dt{d}"
        for k, v in stt.items():
            save[f"{tag}_stat_{k}"] = v
        for k, v in tr.items():
            save[f"{tag}_{k}"] = v
    save.update(T=a.T, dt=c.DT, gamma_frac=GAMMA_FRAC,
                starts=np.array(list(STARTS)), windows=np.array(WINDOWS),
                k_shared=c.spring_constant())
    path = os.path.join(_HERE, "dynamics.npz")
    np.savez_compressed(path, **save)
    print(f"\n  saved {path}")
