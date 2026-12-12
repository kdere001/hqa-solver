"""
Walker-like vertical damping and contact drag for the free-bouncing droplet.

WHY THIS FILE EXISTS
--------------------
`silicone_trapping.py` showed that with Nachbin's silicone parameters our
free-bouncing model still does not trap: two droplets at the side-cavity floors
bounce CHAOTICALLY (0.18-0.36 impacts per drive period, mm-to-cm flights) and
spend 35-93% of the time outside their cavities.  Real walkers bounce in the
period-doubled (2,1) mode -- 0.5 impacts per drive period, sub-mm flights --
and Nachbin's prescribed-bounce models on the same pool keep both droplets
trapped.

Our only impact dissipation is wave radiation (coupled restitution e ~ 0.48),
and the only horizontal dissipation is Stokes air drag plus the "real"-mode
self-drag.  The walker literature carries two more terms:

  1. vertical damping in the contact (Molacek & Bush 2013, JFM 727, 582: the
     log-spring + dashpot of the drop/bath "spring");
  2. a horizontal CONTACT drag (Molacek & Bush 2013, JFM 727, 612; Bush, Oza &
     Molacek 2014 give C = 0.17):

         F_drag = - C sqrt(rho R / sigma) F_N(t) v_x       (only in contact)

     sqrt(rho R/sigma) is in s/cm, so with F_N per unit length this is a force
     per unit length -- the formula carries over to the 2D model unchanged.

Neither is added to HQA.py.  Here:

  * the vertical damping uses the EXISTING ContactModel dashpot `c`.  In
    `DropSystem.update_forces` it acts only while delta > 0, on the RELATIVE
    velocity d(delta)/dt = (read eta_t + v_x eta_x) - v_y, and the total force
    k delta + c d(delta)/dt is clipped at zero (no pulling).  The reaction goes
    into the pressure, so the dashpot also pushes the fluid.  It is set from a
    damping ratio zeta of the reduced-mass contact oscillator:

         c = 2 zeta mu omega_0,   omega_0 = pi / t_c,   k = mu omega_0^2

    and the corresponding DRY restitution (rigid surface, reduced mass, with the
    clipping) is printed by --edry.
  * the contact drag is applied in `DampedDropSystem.kick`, a DropSystem
    subclass, with the F_N cached by update_forces (same explicit treatment as
    the slope force).

Experiments:
  A  --mode   one droplet at the right side-cavity floor of the Galerkin mapped
              pool, silicone parameters, sweep gamma x zeta [x drag], classify
              the bouncing mode with common/mode_classifier.py.
  B  --trap   two droplets at x = -+1.4375, right one released 10% higher,
              10 s, census of mode / impacts / apex / time outside own cavity.

Run (separate processes, at most 4 at a time):
    python experiments/trapped_walker_experiment/damped_bounce.py --edry
    python experiments/trapped_walker_experiment/damped_bounce.py --mode 4.4 0.3 1 --T 2.5
    python experiments/trapped_walker_experiment/damped_bounce.py --modes-report
    python experiments/trapped_walker_experiment/damped_bounce.py --trap 0.86 0.2 1 --tc 0.0045
    python experiments/trapped_walker_experiment/damped_bounce.py --trap 0 0.2 1 --gamma-abs 4.4 --tc 0.0045
    python experiments/trapped_walker_experiment/damped_bounce.py --trap-report
(--mode args: GAMMA ZETA DRAG(0/1); --trap args: FRAC_OF_GAMMA_F ZETA DRAG.)
Best setting found: t_c = 4.5 ms, zeta = 0.2 -> (2,1) for 0.55-0.79 gamma_F;
results and verdict in RESULTS_damped.md.
Outputs: damped_mode_*.npz, damped_trap_*.npz.
"""
import argparse
import glob
import json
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

from HQA import (PhysicalParams, InitialConditions, WaveSimulation,       # noqa: E402
                 DropSystem, ContactModel, PressureKernel,
                 stokes_drag_per_length)
from geometry import build_pool, cavity_centres, X, L, N, DX, DT            # noqa: E402
from mode_classifier import classify, impacts_from_contact               # noqa: E402

F_DRIVE, G0, H0 = 80.0, 981.0, 0.05
T_CONTACT = 3e-3
FL = dict(R=0.035, rho_d=0.949, rho=0.949, sigma=20.6, nu=0.16)   # silicone
C_DRAG = 0.17                       # Bush, Oza & Molacek 2014
SIDE = (0.9, 2.1)                   # drawn side-cavity walls
with open(os.path.join(_HERE, "silicone_thresholds.json")) as _f:
    GAMMA_F = json.load(_f)["gamma_F"]          # 5.4199


class DampedDropSystem(DropSystem):
    """DropSystem + Molacek-Bush contact drag  -C sqrt(rho R/sigma) F_N v_x."""
    drag_coef: float = 0.0          # C sqrt(rho R / sigma), s/cm

    def kick(self, half_dt, g_t):
        super().kick(half_dt, g_t)
        if self.drag_coef:
            for d in self.drops:
                if d.F_N > 0.0:
                    d.vx -= half_dt * self.drag_coef * d.F_N * d.vx / d.mass


def damping_c(mu, zeta, t_c=T_CONTACT):
    return 2.0 * zeta * mu * np.pi / t_c


def dry_restitution(zeta, t_c=T_CONTACT, n=20000):
    """Rigid-surface restitution of mu d'' = -max(k d + c d', 0), and the
    contact time, by direct integration (mass scales out)."""
    w0 = np.pi / t_c
    dt = t_c / n
    d, v = 0.0, 1.0
    t = 0.0
    while True:
        a = -max(w0 ** 2 * d + 2 * zeta * w0 * v, 0.0)
        v += dt * a
        d += dt * v
        t += dt
        if d <= 0.0 or (a == 0.0 and v < 0 and t > dt):
            return -v, t


def build(gamma, zeta, drag, xs, h0s, t_c=T_CONTACT):
    pool, heff = build_pool()
    phys = PhysicalParams(sigma=FL["sigma"], rho=FL["rho"], nu=FL["nu"], g0=G0,
                          gamma=gamma, Omega=2 * np.pi * F_DRIVE)
    R = FL["R"]
    s = max(R, 1.5 * DX)
    m = FL["rho_d"] * np.pi * R ** 2
    ma = PressureKernel(X, L, DX, s).added_mass(pool, phys.rho)
    mu = m * ma / (m + ma)
    model = ContactModel(k=mu * (np.pi / t_c) ** 2, c=damping_c(mu, zeta, t_c),
                         mode="real", kernel_sigma=s,
                         air_drag=stokes_drag_per_length(R))
    wave = WaveSimulation(pool=pool, physical=phys, N=N,
                          init=InitialConditions(np.zeros(N), np.zeros(N)))
    drops = DampedDropSystem(model=model)
    drops.drag_coef = C_DRAG * np.sqrt(FL["rho"] * R / FL["sigma"]) if drag else 0.0
    for x0, h0 in zip(xs, h0s):
        drops.add_drop(x0, R + h0, 0.0, 0.0, radius=R, density=FL["rho_d"])
    drops.bind(wave)
    drops.update_forces(wave)
    return wave, drops, heff, dict(m=m, ma=ma, mu=mu, c=model.c, k=model.k)


def integrate(wave, drops, T, tag, save_every=10):
    nd = len(drops.drops)
    n = int(round(T / DT))
    nrec = n // save_every + 1
    rec = {k: np.full((nrec, nd), np.nan) for k in ("x", "vx", "y", "e")}
    t_rec = np.full(nrec, np.nan)
    tc = np.empty(n)
    con = np.zeros((n, nd), bool)       # delta > 0
    fpos = np.zeros((n, nd), bool)      # F_N > 0
    j, blew = 0, None
    for i in range(n):
        g = wave.g_of_t()
        wave.kick(DT / 2, drops.pressure)
        drops.kick(DT / 2, g)
        wave.drift(DT)
        drops.drift(DT)
        drops.update_forces(wave)
        g1 = wave.g_of_t()
        wave.kick(DT / 2, drops.pressure)
        drops.kick(DT / 2, g1)
        tc[i] = wave.t
        for k, d in enumerate(drops.drops):
            con[i, k] = d.contact
            fpos[i, k] = d.F_N > 0.0
        if not np.isfinite(wave.eta).all():
            blew = wave.t
            print(f"[{tag}] BLEW UP at t = {blew:.4f}", flush=True)
            break
        if i % save_every == 0:
            t_rec[j] = wave.t
            for k, d in enumerate(drops.drops):
                rec["x"][j, k], rec["vx"][j, k] = d.x, d.vx
                rec["y"][j, k], rec["e"][j, k] = d.y, d.e_read
            j += 1
        if i % int(1.0 / DT) == 0:
            print(f"[{tag}] t = {wave.t:5.2f}  x = "
                  + " ".join(f"{d.x:+.4f}" for d in drops.drops), flush=True)
    last = i + 1
    return dict(t=t_rec[:j], tc=tc[:last], contact=con[:last], fpos=fpos[:last],
                blew_up=np.nan if blew is None else blew,
                **{k: v[:j] for k, v in rec.items()})


# ================================================================ analysis

def bounce_stats(t, y, e, tc, contact, R, discard=0.3):
    """Mode, impacts per drive period, per-flight apex of y-R and of the
    clearance y-R-eta_read (median/max), all after the transient."""
    imp = impacts_from_contact(tc, contact)
    lab, info = classify(imp, F_DRIVE, discard=discard)
    t0 = discard * t[-1]
    imp_l = imp[imp > t0]
    per = (len(imp_l) - 1) / ((imp_l[-1] - imp_l[0]) * F_DRIVE) if len(imp_l) > 2 else 0.0
    apex, clr = [], []
    for a, b in zip(imp_l[:-1], imp_l[1:]):
        m = (t >= a) & (t < b)
        if m.any():
            apex.append(np.max(y[m] - R))
            clr.append(np.max(y[m] - R - e[m]))
    gaps = np.diff(imp_l) * F_DRIVE
    f2 = float(np.mean(np.abs(gaps - 2.0) < 0.25)) if gaps.size else 0.0
    apex = np.array(apex) if apex else np.array([np.nan])
    clr = np.array(clr) if clr else np.array([np.nan])
    return dict(label=lab, per=per, apex_med=np.median(apex), apex_max=np.max(apex),
                clr_med=np.median(clr), clr_max=np.max(clr), n_imp=len(imp_l), f2=f2)


def mode_name(gamma, zeta, drag, t_c):
    return f"damped_mode_g{gamma:.2f}_z{zeta:.2f}_d{int(drag)}_tc{t_c*1e3:.1f}.npz"


def run_mode(gamma, zeta, drag, T, t_c):
    pool, heff = build_pool()
    xr = cavity_centres(heff)[1]
    wave, drops, _, par = build(gamma, zeta, drag, [xr], [H0], t_c)
    tag = f"mode g={gamma:.2f} z={zeta:.2f} d={int(drag)} tc={t_c*1e3:.1f}"
    out = integrate(wave, drops, T, tag)
    np.savez_compressed(os.path.join(_HERE, mode_name(gamma, zeta, drag, t_c)),
                        gamma=gamma, zeta=zeta, drag=drag, t_c=t_c, T=T,
                        R=FL["R"], x0=xr, **par, **out)


def modes_report():
    rows = []
    for p in sorted(glob.glob(os.path.join(_HERE, "damped_mode_*.npz"))):
        r = np.load(p)
        R = float(r["R"])
        s = bounce_stats(r["t"], r["y"][:, 0], r["e"][:, 0], r["tc"],
                         r["contact"][:, 0], R)
        sf = bounce_stats(r["t"], r["y"][:, 0], r["e"][:, 0], r["tc"],
                          r["fpos"][:, 0], R)
        rows.append((float(r["t_c"]), int(r["drag"]), float(r["zeta"]),
                     float(r["gamma"]), s, sf, float(np.ptp(r["x"][:, 0])),
                     float(r["blew_up"])))
    rows.sort(key=lambda q: q[:4])
    print(f"{'tc':>4} {'drag':>4} {'zeta':>5} {'gamma':>6} {'G/GF':>5} "
          f"{'mode':>8} {'imp/per':>7} {'apex med':>9} {'apex max':>9} "
          f"{'clr med':>8} {'clr max':>8} {'f2':>5} {'mode(F>0)':>9} {'x ptp':>6}")
    for tcv, dr, z, g, s, sf, xp, bl in rows:
        print(f"{tcv*1e3:4.1f} {dr:>4} {z:5.2f} {g:6.2f} {g/GAMMA_F:5.2f} "
              f"{s['label']:>8} {s['per']:7.3f} {s['apex_med']*1e4:7.0f}um "
              f"{s['apex_max']*1e4:7.0f}um {s['clr_med']*1e4:6.0f}um "
              f"{s['clr_max']*1e4:6.0f}um {s['f2']:5.2f} {sf['label']:>9} {xp:6.3f}"
              + ("  BLEW UP" if np.isfinite(bl) else ""))


def trap_name(frac, zeta, drag, t_c, gamma_abs=None):
    gtag = f"G{gamma_abs:.2f}" if gamma_abs else f"f{frac:.2f}"
    return f"damped_trap_{gtag}_z{zeta:.2f}_d{int(drag)}_tc{t_c*1e3:.1f}.npz"


def run_trap(frac, zeta, drag, T, t_c, gamma_abs=None):
    gamma = gamma_abs if gamma_abs else frac * GAMMA_F
    pool, heff = build_pool()
    xl, xr = cavity_centres(heff)
    # right droplet released 10% higher: breaks the exact mirror symmetry
    wave, drops, _, par = build(gamma, zeta, drag, [xl, xr], [H0, 1.1 * H0], t_c)
    tag = f"trap g={gamma:.3f} z={zeta:.2f} d={int(drag)}"
    out = integrate(wave, drops, T, tag)
    np.savez_compressed(os.path.join(_HERE, trap_name(frac, zeta, drag, t_c, gamma_abs)),
                        gamma=gamma, frac=gamma / GAMMA_F, zeta=zeta, drag=drag,
                        t_c=t_c, T=T, R=FL["R"], **par, **out)


def trap_report():
    print(f"{'gamma':>6} {'G/GF':>5} {'zeta':>5} {'drag':>4} {'drop':>4} "
          f"{'mode':>8} {'imp/per':>7} {'f2':>5} {'apex med':>9} {'apex max':>9} "
          f"{'outside':>8} {'x range':>17} {'osc 2nd half':>12} {'rms vx':>7}")
    for p in sorted(glob.glob(os.path.join(_HERE, "damped_trap_*.npz"))):
        r = np.load(p)
        R = float(r["R"])
        t, x, vx = r["t"], r["x"], r["vx"]
        late = t > 0.5 * t[-1]
        for k in range(2):
            s = bounce_stats(t, r["y"][:, k], r["e"][:, k], r["tc"],
                             r["contact"][:, k], R)
            sgn = -1 if k == 0 else 1
            inside = (sgn * x[:, k] > SIDE[0]) & (sgn * x[:, k] < SIDE[1])
            print(f"{float(r['gamma']):6.3f} {float(r['frac']):5.2f} "
                  f"{float(r['zeta']):5.2f} {int(r['drag']):>4} {k:>4} "
                  f"{s['label']:>8} {s['per']:7.3f} {s['f2']:5.2f} {s['apex_med']*1e4:7.0f}um "
                  f"{s['apex_max']*1e4:7.0f}um {1-inside.mean():8.1%} "
                  f"{x[:, k].min():+8.3f}..{x[:, k].max():+7.3f} "
                  f"{np.ptp(x[late, k]):12.3f} {np.sqrt(np.mean(vx[:, k]**2)):7.3f}")
        if np.isfinite(r["blew_up"]):
            print(f"       BLEW UP at t = {float(r['blew_up']):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--edry", action="store_true")
    ap.add_argument("--mode", nargs=3, type=float, metavar=("GAMMA", "ZETA", "DRAG"))
    ap.add_argument("--trap", nargs=3, type=float, metavar=("FRAC", "ZETA", "DRAG"))
    ap.add_argument("--gamma-abs", type=float, default=None,
                    help="with --trap: absolute gamma instead of FRAC")
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--tc", type=float, default=T_CONTACT)
    ap.add_argument("--modes-report", action="store_true")
    ap.add_argument("--trap-report", action="store_true")
    a = ap.parse_args()
    if a.edry:
        for z in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
            e, tcon = dry_restitution(z, a.tc)
            print(f"  zeta = {z:4.2f}   e_dry = {e:.3f}   contact = {tcon*1e3:.2f} ms")
    if a.mode:
        g, z, d = a.mode
        run_mode(g, z, bool(d), a.T or 2.5, a.tc)
    if a.trap:
        f, z, d = a.trap
        run_trap(f, z, bool(d), a.T or 10.0, a.tc, a.gamma_abs)
    if a.modes_report:
        modes_report()
    if a.trap_report:
        trap_report()
