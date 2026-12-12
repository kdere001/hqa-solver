"""
One droplet in the MIDDLE cavity of the mapped (Galerkin) pool, released with a
small x offset.  Goal: find parameters where it bounces and walks back and forth
between the cavity walls without escaping.

Model choices (walking_1d_note.tex):
  load      F / W_eq, W_eq = 4 / k_*  (k_* = 12.55 /cm): a 1D line load with the
            same walking threshold as the 3D drop on a 2D bath.  The drop is a
            cylinder of density rho_d * 4R / (3 W_eq), so pi R^2 rho_eff = m3/W_eq.
  spring    k = m (pi/t_c)^2, the drop's own deformation only (the bath's
            stiffness and added mass are in the wave solver); t_c = 4.9 ms is the
            static compliance of a sphere under a point load.
  dashpot   c = 2 zeta m pi/t_c.
  drag      Molacek-Bush contact drag C sqrt(rho R/sigma) F_N v, C = 0.17, plus
            Stokes air drag on the sphere per unit W_eq.
  Gamma     as a fraction of the pool's own Faraday threshold (5.4199).

Run:
    python experiments/trapped_walker_experiment/cavity_walker.py --run FRAC ZETA [--tc 0.0049] [--x0 0.05] [--T 10]
    python experiments/trapped_walker_experiment/cavity_walker.py --report
Outputs: experiments/trapped_walker_experiment/cavity_walker/cw_*.npz
"""
import argparse
import glob
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                       # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import damped_bounce as db                                                # noqa: E402
from HQA import (PhysicalParams, InitialConditions, WaveSimulation,       # noqa: E402
                 ContactModel)

OUT = os.path.join(_HERE, "cavity_walker")
os.makedirs(OUT, exist_ok=True)

K_STAR = 12.55
W_EQ = 4.0 / K_STAR                 # 0.319 cm
R = db.FL["R"]
MID = 0.5                           # middle-cavity walls at |x| = 0.5 (drawn)
CAVS = {"mid": (0.0, (-0.5, 0.5)),      # centre, drawn walls
        "right": (1.4375, (0.9, 2.1))}  # deepest point of the recovered profile


def name(frac, zeta, t_c, x0, w, C=db.C_DRAG, cav="mid", h0=db.H0):
    tag = (("" if C == db.C_DRAG else f"_C{C:.2f}") + ("" if cav == "mid" else f"_{cav}")
           + ("" if h0 == db.H0 else f"_h{h0:.3f}"))
    return os.path.join(OUT, f"cw_g{frac:.3f}_z{zeta:.2f}_tc{t_c*1e3:.1f}"
                             f"_x{x0:.3f}_W{w:.3f}{tag}.npz")


def build(gamma, zeta, t_c, x0, w=W_EQ, h0=db.H0, C=db.C_DRAG):
    pool, heff = db.build_pool()
    fl = db.FL
    phys = PhysicalParams(sigma=fl["sigma"], rho=fl["rho"], nu=fl["nu"], g0=db.G0,
                          gamma=gamma, Omega=2 * np.pi * db.F_DRIVE)
    rho_eff = fl["rho_d"] * 4.0 * R / (3.0 * w)
    m = rho_eff * np.pi * R ** 2
    w0 = np.pi / t_c
    s = max(R, 1.5 * db.DX)
    model = ContactModel(k=m * w0 ** 2, c=2.0 * zeta * m * w0, mode="real",
                         kernel_sigma=s, air_drag=6 * np.pi * 1.81e-4 * R / w)
    wave = WaveSimulation(pool=pool, physical=phys, N=db.N,
                          init=InitialConditions(np.zeros(db.N), np.zeros(db.N)))
    drops = db.DampedDropSystem(model=model)
    drops.drag_coef = C * np.sqrt(fl["rho"] * R / fl["sigma"])
    drops.add_drop(x0, R + h0, 0.0, 0.0, radius=R, density=rho_eff)
    drops.bind(wave)
    drops.update_forces(wave)
    return wave, drops


def run(frac, zeta, t_c, x0, T, w=W_EQ, C=db.C_DRAG, cav="mid", h0=db.H0):
    gamma = frac * db.GAMMA_F
    xc = CAVS[cav][0]
    wave, drops = build(gamma, zeta, t_c, xc + x0, w, h0=h0, C=C)
    tag = f"{cav} g{frac:.3f} z{zeta:.2f} tc{t_c*1e3:.1f} x0{x0:+.3f} W{w:.3f} C{C:.2f}"
    res = db.integrate(wave, drops, T, tag)
    np.savez_compressed(name(frac, zeta, t_c, x0, w, C, cav, h0), frac=frac, gamma=gamma,
                        zeta=zeta, t_c=t_c, x0=x0, W=w, C=C, cav=cav, h0=h0, T=T, **res)


def summarize(p):
    r = np.load(p)
    t, x, vx = r["t"], r["x"][:, 0], r["vx"][:, 0]
    st = db.bounce_stats(t, r["y"][:, 0], r["e"][:, 0], r["tc"],
                         r["contact"][:, 0], R)
    late = t > 0.4 * t[-1]
    xl = x[late]
    # turning points of x(t): sign changes of vx
    s = np.sign(vx[late])
    turns = int(np.sum(s[1:] * s[:-1] < 0))
    period = 2 * (t[late][-1] - t[late][0]) / turns if turns >= 2 else np.nan
    cav = str(r["cav"]) if "cav" in r else "mid"
    xc, (lo, hi) = CAVS[cav]
    band = 0.4 * (hi - lo) / 2                    # outer 60% of each half
    side = np.where(x > xc + band, 1, np.where(x < xc - band, -1, 0))
    nz = side[side != 0]
    switches = int(np.sum(nz[1:] != nz[:-1])) if nz.size else 0
    return dict(switches=switches, frac=float(r["frac"]), zeta=float(r["zeta"]), t_c=float(r["t_c"]),
                x0=float(r["x0"]), W=float(r["W"]),
                C=float(r["C"]) if "C" in r else db.C_DRAG, mode=st["label"], f2=st["f2"],
                per=st["per"], xmin=float(xl.min()), xmax=float(xl.max()),
                cav=str(r["cav"]) if "cav" in r else "mid",
                escaped=bool(np.any((x < CAVS[str(r["cav"]) if "cav" in r else "mid"][1][0])
                                    | (x > CAVS[str(r["cav"]) if "cav" in r else "mid"][1][1]))),
                vrms=float(np.sqrt(np.mean(vx[late] ** 2))), turns=turns,
                period=period, blew=float(r["blew_up"]), T=float(t[-1]))


def report():
    rows = [summarize(p) for p in sorted(glob.glob(os.path.join(OUT, "cw_*.npz")))]
    print(f"{'cav':>5} {'C':>4} {'G/GF':>5} {'zeta':>4} {'tc':>4} {'x0':>6} {'W':>5} {'mode':>8} {'f2':>4} "
          f"{'imp/T':>5} {'x range (late)':>17} {'esc':>3} {'vrms':>5} "
          f"{'turns':>5} {'T_osc':>6} {'t_end':>5} {'sw':>3}")
    for d in sorted(rows, key=lambda d: (d["cav"], d["C"], d["W"], d["t_c"], d["zeta"], d["frac"])):
        print(f"{d['cav']:>5} {d['C']:4.2f} {d['frac']:5.3f} {d['zeta']:4.2f} {d['t_c']*1e3:4.1f} {d['x0']:+6.3f} "
              f"{d['W']:5.3f} {d['mode']:>8} {d['f2']:4.2f} {d['per']:5.3f} "
              f"{d['xmin']:+8.3f}..{d['xmax']:+7.3f} {'Y' if d['escaped'] else '-':>3} "
              f"{d['vrms']:5.2f} {d['turns']:5d} {d['period']:6.2f} {d['T']:5.1f} {d['switches']:3d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=2, type=float, metavar=("FRAC", "ZETA"))
    ap.add_argument("--tc", type=float, default=0.0049)
    ap.add_argument("--x0", type=float, default=0.05)
    ap.add_argument("--W", type=float, default=W_EQ)
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--C", type=float, default=db.C_DRAG)
    ap.add_argument("--cav", choices=list(CAVS), default="mid")
    ap.add_argument("--h0", type=float, default=db.H0)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.run:
        run(a.run[0], a.run[1], a.tc, a.x0, a.T, a.W, a.C, a.cav, a.h0)
    if a.report:
        report()
