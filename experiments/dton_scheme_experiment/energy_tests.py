"""
E1 + E2 -- does each scheme conserve what an unforced, inviscid bath must?

WHY THIS FILE EXISTS
--------------------
At gamma = 0, nu = 0 and no air drag the Zakharov Hamiltonian is
time-independent and has no sink, so the total energy is conserved EXACTLY by
the continuum problem, and the Stormer-Verlet step conserves a nearby
quantity: the measured drift must be integrator error, O(dt^2), and must shrink
by ~4x when dt is halved.  That convergence is the test, not the size of the
number.  A drift that does NOT shrink with dt belongs to the operator.

Volume is conserved exactly too: d/dt int eta dx = dx 1^T D phi, so it is set
by the operator's column sums alone (E0 measured 2.9e-8 galerkin, 0.81 nachbin).

  --bath    E1.  No droplet.  A Gaussian bump of eta in the right cavity,
            phi = 0, run 2 s at dt, dt/2, dt/4 for both schemes.  The cleanest
            possible case: nothing but the operator and the integrator.

  --drop    E2.  One droplet released from h0 = 0.05 cm at the right-cavity
            floor x = +1.4375, at dt and dt/2 (and dt/4 for galerkin).  Adds the contact coupling,
            which is exactly adjoint (ghost_method_experiment), so a galerkin
            drift that converges with dt again means a closed budget.
            Fluid momentum is recorded DESCRIPTIVELY: the bottom breaks
            translation invariance, so neither scheme should conserve it.

  --mirror  the symmetric-state anomaly.  A droplet released at rest at x = 0,
            the exact mirror point of the pool, drifts by ~0.04 cm in 1 s under
            galerkin and ~5e-5 cm under nachbin.  Nothing in the continuum
            problem breaks the mirror symmetry, so one of three things is
            happening:
              (a) the symmetric state is UNSTABLE and round-off is amplified;
              (b) the galerkin operator's larger mirror defect (E0: 9.4e-6
                  against 2.3e-6) is FORCING the drift;
              (c) a bug.
            Runs that separate them, all 1.5 s, gamma = 0:
              as-is          galerkin, D as built
              sym            D replaced by (D + R D R)/2 -- exactly mirror
                             symmetric -- in a LOCAL copy (pool._D_map is
                             monkeypatched; HQA is not edited)
              sym+1e-9/1e-6  the same, released 1e-9 / 1e-6 cm off centre
              as-is dt/2     time-step dependence
              nachbin        the other scheme, as-is
              sym+1e-6 visc  nu = 0.2 with air drag: does viscosity stabilise it?
            If `sym` stays at x = 0 exactly, nothing but the operator breaks
            symmetry (rules out (c) in the coupling).  If the seeded runs grow
            at one exponential rate independent of seed size and dt, the state
            is physically unstable and (b) only supplies the seed.

Energy is the form the discrete dynamics conserves (common.wave_energy: the
surface-tension term as -eta.eta_xx).  The repo's `WaveSimulation.energy()`
drops the Nyquist mode from that term and so has a dt-independent floor on a
mapped pool; it is recorded alongside as E_repo so the difference is visible.

Writes energy_bath.npz, energy_drop.npz, mirror.npz.  Plots nothing.

Run:  python experiments/dton_scheme_experiment/energy_tests.py --all      # ~5 min, 6 procs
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

DT = c.DT
T_BATH, T_DROP, T_MIRROR = 2.0, 2.0, 1.5
BUMP_AMP, BUMP_WIDTH = 0.01, 0.15        # cm; well resolved (4.8 dx)
SAMPLE_DT = 32 * DT                      # energy sampling interval, all dt


def bump():
    xc = c.right_cavity_centre()
    return BUMP_AMP * np.exp(-((c.X - xc) / BUMP_WIDTH) ** 2)


# ================================================================== workers

def bath_case(args):
    scheme, div = args
    dt = DT / div
    wave, drops = c.build(scheme, x0=None, nu=0.0, drag=False, eta0=bump())
    r = c.integrate(wave, drops, T_BATH, dt, every=int(round(SAMPLE_DT / dt)),
                    label=f"bath {scheme} dt/{div}")
    return (scheme, div), {k: r[k] for k in ("t", "E", "E_repo", "mass", "eta_max")}


def drop_case(args):
    scheme, div = args
    dt = DT / div
    wave, drops = c.build(scheme, x0=c.right_cavity_centre(), nu=0.0, drag=False)
    r = c.integrate(wave, drops, T_DROP, dt, every=int(round(SAMPLE_DT / dt)),
                    label=f"drop {scheme} dt/{div}")
    sub = int(round(SAMPLE_DT / dt))         # keep the path at the sample rate
    out = {k: r[k] for k in ("t", "E", "E_repo", "mass", "P", "eta_max")}
    out.update({k: r[k][::sub] for k in ("x", "vx", "y")})
    out["n_impacts"] = int((r["contact"][1:] & ~r["contact"][:-1]).sum())
    return (scheme, div), out


MIRROR_CASES = {
    # name           scheme      symmetrise  x0     dt div  nu    drag
    "asis":         ("galerkin", False, 0.0,  1, 0.0, False),
    "sym":          ("galerkin", True,  0.0,  1, 0.0, False),
    "sym_seed1e-9": ("galerkin", True,  1e-9, 1, 0.0, False),
    "sym_seed1e-6": ("galerkin", True,  1e-6, 1, 0.0, False),
    "asis_dt2":     ("galerkin", False, 0.0,  2, 0.0, False),
    "nachbin":      ("nachbin",  False, 0.0,  1, 0.0, False),
    "sym_seed1e-6_visc": ("galerkin", True, 1e-6, 1, c.NU, True),
}


def mirror_case(name):
    scheme, symm, x0, div, nu, drag = MIRROR_CASES[name]
    pool, _ = c.get_pool(scheme)
    if symm:
        D = c.dense_operator("galerkin")
        R = c.mirror_matrix()
        pool._D_map = 0.5 * (D + R @ D @ R)      # local monkeypatch only
    dt = DT / div
    wave, drops = c.build(scheme, x0=x0, nu=nu, drag=drag)
    every = int(round(SAMPLE_DT / dt))
    r = c.integrate(wave, drops, T_MIRROR, dt, every=every, label=name)
    out = {"t": r["t"], "E": r["E"]}
    out.update({k: r[k][::every] for k in ("x", "vx")})
    out["mirror_defect"] = (np.abs(pool._D_map - c.mirror_matrix() @ pool._D_map
                                   @ c.mirror_matrix()).max()
                            / np.abs(pool._D_map).max()
                            if scheme == "galerkin" else np.nan)
    return name, out


# ================================================================ reporting

def growth_rate(t, x, lo=1e-8, hi=1e-3, tmin=0.3):
    """Least-squares exponential rate of |x| over the window lo < |x| < hi."""
    a = np.abs(x)
    m = (a > lo) & (a < hi) & (t > tmin)
    if m.sum() < 10:
        return np.nan
    return float(np.polyfit(t[m], np.log(a[m]), 1)[0])


def run_bath(jobs):
    cases = [(s, d) for s in c.SCHEMES for d in (1, 2, 4)]
    with ProcessPoolExecutor(jobs) as ex:
        res = dict(ex.map(bath_case, cases))
    print("\nE1  bath only: gamma=0, nu=0, Gaussian bump in the right cavity, "
          f"T = {T_BATH} s")
    print(f"  {'scheme':>9} {'dt':>6} {'max|dE|/E0':>12} {'ratio':>6} "
          f"{'E(T)/E0-1':>11} {'repo form':>10} {'max|dmass|/int|eta0|':>21} "
          f"{'eta_max end':>11}")
    save = {}
    m0 = c.DX * np.abs(bump()).sum()
    for s in c.SCHEMES:
        prev = None
        for d in (1, 2, 4):
            r = res[(s, d)]
            E = r["E"]
            dE = c.energy_drift(E, abs(E[0]))
            dEr = c.energy_drift(r["E_repo"], abs(r["E_repo"][0]))
            dm = np.nanmax(np.abs(r["mass"] - r["mass"][0])) / m0
            rat = f"{prev/dE:6.2f}" if prev else ""
            print(f"  {s:>9} {'dt/'+str(d):>6} {dE:12.3e} {rat:>6} "
                  f"{E[np.isfinite(E)][-1]/E[0]-1:+11.3e} {dEr:10.3e} {dm:21.3e} "
                  f"{r['eta_max'][-1]:11.3e}")
            save[f"{s}_dt{d}_dE_repo"] = dEr
            prev = dE
            for k, v in r.items():
                save[f"{s}_dt{d}_{k}"] = v
            save[f"{s}_dt{d}_dE"] = dE
            save[f"{s}_dt{d}_dmass"] = dm
    save.update(T=T_BATH, dt=DT, amp=BUMP_AMP, width=BUMP_WIDTH)
    path = os.path.join(_HERE, "energy_bath.npz")
    np.savez_compressed(path, **save)
    print(f"  saved {path}")


DROP_DIVS = {"galerkin": (1, 2, 4), "nachbin": (1, 2)}


def run_drop(jobs):
    cases = [(s, d) for s in c.SCHEMES for d in DROP_DIVS[s]]
    with ProcessPoolExecutor(jobs) as ex:
        res = dict(ex.map(drop_case, cases))
    print("\nE2  one droplet at the right-cavity floor: gamma=0, nu=0, no drag, "
          f"T = {T_DROP} s")
    print(f"  E_release = m g h0 = {c.E_RELEASE:.4f} erg/cm")
    print(f"  {'scheme':>9} {'dt':>5} {'max|dE|/E_rel':>14} {'ratio':>6} "
          f"{'max|dE|/E0':>11} {'repo/E_rel':>10} {'max|dmass|':>11} {'P range':>10} "
          f"{'x drift':>9} {'impacts':>7}")
    save = {}
    for s in c.SCHEMES:
        prev = None
        for d in DROP_DIVS[s]:
            r = res[(s, d)]
            E = r["E"]
            dEr = c.energy_drift(E, c.E_RELEASE)
            dE0 = c.energy_drift(E, abs(E[0]))
            dRr = c.energy_drift(r["E_repo"], c.E_RELEASE)
            save[f"{s}_dt{d}_dE_repo_rel"] = dRr
            dm = np.nanmax(np.abs(r["mass"] - r["mass"][0]))
            P = r["P"]
            xd = c.unwrap_x(r["x"])
            rat = f"{prev/dEr:6.2f}" if prev else ""
            print(f"  {s:>9} {'dt/'+str(d):>5} {dEr:14.3e} {rat:>6} {dE0:11.3e} "
                  f"{dRr:10.3e} "
                  f"{dm:11.3e} {np.nanmax(P)-np.nanmin(P):10.3e} "
                  f"{xd[-1]-xd[0]:+9.5f} {r['n_impacts']:7d}")
            prev = dEr
            for k, v in r.items():
                save[f"{s}_dt{d}_{k}"] = v
            save[f"{s}_dt{d}_dE_rel"] = dEr
            save[f"{s}_dt{d}_dE0"] = dE0
            save[f"{s}_dt{d}_dmass"] = dm
    save.update(T=T_DROP, dt=DT, E_release=c.E_RELEASE)
    path = os.path.join(_HERE, "energy_drop.npz")
    np.savez_compressed(path, **save)
    print(f"  saved {path}")


def run_mirror(jobs):
    with ProcessPoolExecutor(jobs) as ex:
        res = dict(ex.map(mirror_case, list(MIRROR_CASES)))
    print(f"\nmirror anomaly: droplet released at x = 0, gamma = 0, T = {T_MIRROR} s")
    print(f"  {'case':>18} {'mirror defect':>13} {'|x|(0.5)':>9} {'|x|(1.0)':>9} "
          f"{'|x|(1.5)':>9} {'rate 1/s':>9}")
    save = {}
    for name in MIRROR_CASES:
        r = res[name]
        t, x = r["t"], c.unwrap_x(r["x"])
        at = [np.abs(np.interp(tt, t, x)) for tt in (0.5, 1.0, 1.5)]
        gr = growth_rate(t, x)
        print(f"  {name:>18} {r['mirror_defect']:13.2e} {at[0]:9.2e} {at[1]:9.2e} "
              f"{at[2]:9.2e} {gr:9.2f}")
        for k, v in r.items():
            save[f"{name}_{k}"] = v
        save[f"{name}_rate"] = gr
    save["cases"] = np.array(list(MIRROR_CASES))
    save.update(T=T_MIRROR, dt=DT)
    path = os.path.join(_HERE, "mirror.npz")
    np.savez_compressed(path, **save)
    print(f"  saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bath", action="store_true", help="E1")
    ap.add_argument("--drop", action="store_true", help="E2")
    ap.add_argument("--mirror", action="store_true", help="symmetric-state anomaly")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if not (a.bath or a.drop or a.mirror or a.all):
        ap.error("pick --bath, --drop, --mirror or --all")
    if a.bath or a.all:
        run_bath(a.jobs)
    if a.drop or a.all:
        run_drop(a.jobs)
    if a.mirror or a.all:
        run_mirror(a.jobs)
