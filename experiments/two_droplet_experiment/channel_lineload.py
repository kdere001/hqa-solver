"""
The line-load hypothesis: a 3D droplet in a quasi-1D channel loads the 1D wave
field with F/W, not with F spread over its own diameter.

WHY THIS FILE EXISTS
--------------------
Both droplet models on the 1D-surface pool push the bath much harder than a
real droplet in a channel would:

    Nachbin's prescribed bounce: P = F/(pi R^2) on |x| < R  ->  line load 2F/(pi R)
                                                            ~ 3.0 dyn/cm on average
    our free cylinder:           weight per length rho_d pi R^2 g ~ 3.6 dyn/cm
    3D droplet, channel W:       m g / W, W = 1.5 lambda_F   ~ 0.24 dyn/cm

The quasi-1D experiments (Filoux et al., PRF 2, 013601, 2017) walk best in
channels ~1.5 lambda_F wide.  Projecting a point force onto the channel's
uniform cross mode gives exactly F/W, so a 1D wave field driven by a real
droplet sees a load ~13x weaker than either model applies.  That would explain
why the prescribed model walks too fast (amplitudes 3-5x Nachbin's) and why
cutting its pressure to 0.1x trapped the droplets (RESULTS_prescribed.md).

Both models are run in the "channel" reading -- the WAVE sees F/W, the DROPLET
keeps its 3D mass and a LOCAL (3D) contact:

  prescribed  Nachbin's model unchanged except the pressure is scaled by
              pi R / (2 W), so its line load is F/W.  Contact phase AS WRITTEN
              (sin drive, contact at t = n T_F) -- no phase shift.
  free        every per-length droplet quantity is the 3D one divided by W:
              mass m3/W (density rho_d * 4R/(3W)), spring k = (m3/W)(pi/t_c)^2
              with t_c the droplet's own 3D contact time (NOT the reduced mass
              with the 1D bath's added mass -- the impact is local, the bath
              under a 3D drop is not a per-length strip), dashpot from a
              damping ratio zeta, Molacek-Bush contact drag C = 0.17.  The
              spread/read footprint is unchanged (s = max(R, 1.5 dx)).

Run (separate processes, at most four at a time):
    python experiments/two_droplet_experiment/channel_lineload.py --pre ch15_two44
    python experiments/two_droplet_experiment/channel_lineload.py --free 1.5 0.90 0.003 0.2
    python experiments/two_droplet_experiment/channel_lineload.py --report
Outputs: prescribed_ch*.npz (prescribed cases), channel_free_*.npz.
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
           os.path.join(_ROOT, "experiments", "trapped_walker_experiment"),
           os.path.join(_ROOT, "experiments", "nachbin_validation_experiment"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prescribed_bounce as pb                                            # noqa: E402
import damped_bounce as db                                                # noqa: E402
from HQA import (PhysicalParams, InitialConditions, WaveSimulation,      # noqa: E402
                 ContactModel, stokes_drag_per_length)

LAMBDA_F = 0.475                     # silicone, 80 Hz (silicone_trapping.py)
R = db.FL["R"]


def pscale(w_over_lambda):
    """Factor that turns Nachbin's line load 2F/(pi R) into F/W."""
    return np.pi * R / (2.0 * w_over_lambda * LAMBDA_F)


# ----------------------------------------------------------- prescribed --
# name -> (n drops, gamma, W / lambda_F)
PRE = {
    "ch15_single44": (1, 4.4, 1.5),
    "ch10_two44": (2, 4.4, 1.0),
    "ch15_two44": (2, 4.4, 1.5),
    "ch20_two44": (2, 4.4, 2.0),
    "ch15_two086": (2, 0.86 * pb.GAMMA_F, 1.5),
    "ch15_two092": (2, 0.92 * pb.GAMMA_F, 1.5),
}
for _n, (_nd, _g, _w) in PRE.items():
    pb.CASES[_n] = (_nd, _g, "tophat", 10.0)
    pb.PSCALE[_n] = pscale(_w)


# ----------------------------------------------------------------- free --

def build_free(gamma, w_over_lambda, t_c, zeta, xs, h0s):
    pool, heff = db.build_pool()
    fl = db.FL
    phys = PhysicalParams(sigma=fl["sigma"], rho=fl["rho"], nu=fl["nu"], g0=db.G0,
                          gamma=gamma, Omega=2 * np.pi * db.F_DRIVE)
    W = w_over_lambda * LAMBDA_F
    rho_eff = fl["rho_d"] * 4.0 * R / (3.0 * W)       # pi R^2 rho_eff = m3 / W
    m = rho_eff * np.pi * R ** 2
    w0 = np.pi / t_c
    s = max(R, 1.5 * db.DX)
    model = ContactModel(k=m * w0 ** 2, c=2.0 * zeta * m * w0, mode="real",
                         kernel_sigma=s,
                         # Stokes drag on the 3D sphere, per unit channel width
                         air_drag=6 * np.pi * 1.81e-4 * R / W)
    wave = WaveSimulation(pool=pool, physical=phys, N=db.N,
                          init=InitialConditions(np.zeros(db.N), np.zeros(db.N)))
    drops = db.DampedDropSystem(model=model)
    drops.drag_coef = db.C_DRAG * np.sqrt(fl["rho"] * R / fl["sigma"])
    for x0, h0 in zip(xs, h0s):
        drops.add_drop(x0, R + h0, 0.0, 0.0, radius=R, density=rho_eff)
    drops.bind(wave)
    drops.update_forces(wave)
    return wave, drops, heff


def free_name(w, frac, t_c, zeta):
    return f"channel_free_W{w:.1f}_g{frac:.2f}_tc{t_c*1e3:.1f}_z{zeta:.2f}.npz"


def run_free(w, frac, t_c, zeta, T=10.0):
    gamma = frac * db.GAMMA_F
    pool, heff = db.build_pool()
    xl, xr = db.cavity_centres(heff)
    wave, drops, _ = build_free(gamma, w, t_c, zeta, [xl, xr], [db.H0, 1.1 * db.H0])
    tag = f"free W={w} G/GF={frac} tc={t_c*1e3:.1f} z={zeta}"
    res = db.integrate(wave, drops, T, tag)
    np.savez_compressed(os.path.join(_HERE, free_name(w, frac, t_c, zeta)),
                        W=w, frac=frac, gamma=gamma, t_c=t_c, zeta=zeta, T=T, **res)


# --------------------------------------------------------------- report --

def report():
    print("PRESCRIBED (Nachbin, phase as written, line load F/W)")
    names = [n for n in PRE if os.path.exists(os.path.join(pb._HERE, f"prescribed_{n}.npz"))]
    print(f"{'case':>14} {'gamma':>6} {'G/GF':>5} {'drop':>4} {'outside':>8} "
          f"{'x range':>17} {'osc 2nd':>8} {'rms vx':>7} {'rms vx 2h':>9} {'eta max':>8}")
    for r in pb.census(names):
        print(f"{r['case']:>14} {r['gamma']:6.3f} {r['frac']:5.2f} {r['drop']:>4} "
              f"{r['outside']:8.1%} {r['xmin']:+8.3f}..{r['xmax']:+7.3f} "
              f"{r['osc']:8.3f} {r['rms_v']:7.3f} {r['rms_v_late']:9.3f} "
              f"{r['eta_max']:8.4f}")
    print("\nFREE (3D drop mass/W, own t_c, dashpot zeta, contact drag)")
    print(f"{'W/lF':>4} {'G/GF':>5} {'tc':>4} {'zeta':>5} {'drop':>4} {'mode':>9} "
          f"{'imp/per':>7} {'f2':>5} {'apex med':>9} {'outside':>8} {'osc 2nd':>8} "
          f"{'rms vx':>7}")
    for p in sorted(glob.glob(os.path.join(_HERE, "channel_free_*.npz"))):
        r = np.load(p)
        t, x, vx = r["t"], r["x"], r["vx"]
        for k in range(x.shape[1]):
            st = db.bounce_stats(t, r["y"][:, k], r["e"][:, k], r["tc"],
                                 r["contact"][:, k], R)
            a = np.abs(x[:, k])
            out = float(np.mean((a < db.SIDE[0]) | (a > db.SIDE[1])))
            late = t > 0.5 * t[-1]
            print(f"{float(r['W']):4.1f} {float(r['frac']):5.2f} "
                  f"{float(r['t_c'])*1e3:4.1f} {float(r['zeta']):5.2f} {k:>4} "
                  f"{st['label']:>9} {st['per']:7.3f} {st['f2']:5.2f} "
                  f"{st['apex_med']*1e4:7.0f}um {out:8.1%} "
                  f"{np.ptp(x[late, k]):8.3f} {np.sqrt(np.mean(vx[:, k]**2)):7.3f}")
        if np.isfinite(r["blew_up"]):
            print(f"     BLEW UP at t = {float(r['blew_up']):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", choices=list(PRE))
    ap.add_argument("--free", nargs=4, type=float, metavar=("W_OVER_LAMBDA", "FRAC", "TC", "ZETA"))
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.pre:
        pb.run(a.pre)
    if a.free:
        w, frac, t_c, zeta = a.free
        run_free(w, frac, t_c, zeta, a.T)
    if a.report:
        report()
