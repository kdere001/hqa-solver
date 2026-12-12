"""
Extract the free model's contact-force profile F_N(t) from the flat-bath sweep
runs (sop_verification/sweep/runs/*.npz), folded onto one Faraday period
[0, 2T) in ABSOLUTE drive phase (g = g0(1 + Gam sin(Om t))), late window.

F_N from the vertical momentum balance of the saved record (every 8 steps):
    m dvy/dt = -m g(t) + F_N - D_air vy   ->   F_N = m (dvy/dt + g(t)) + D_air vy
(the dashpot/spring split does not matter; the drop is the only thing pushing).
Also returns mean impact (contact onset) phase in analyze.py's convention:
phi = Om t_on mod 2 pi, circular mean, on the delta>0 onsets.

Output: free_profiles.npz  (one entry per run: tt, F(t) folded/averaged,
mean F, onset phase, v_net, regime-ish diagnostics).
"""
import glob
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_SWEEP = os.path.abspath(os.path.join(_HERE, "..", "sop_verification", "sweep"))
import wtheory as W                                                      # noqa: E402

G0 = 981.0
MU_AIR = 1.81e-4
NBIN = 200                      # bins per Faraday period (2T): 1.25e-4 s


def profile(path, late=0.5):
    r = np.load(path, allow_pickle=True)
    T_run = float(r["T"])
    gam = float(r["gamma"])
    m = float(r["m"])
    R = float(r["R"])
    load = str(r["load"])
    W_ = 1.5 * W.LAMBDA_F
    D_air = 3 * np.pi * MU_AIR if load == "cyl" else 6 * np.pi * MU_AIR * R / W_
    rec = r["rec"]
    t, x, vx, y, vy = rec[:, 0], rec[:, 1], rec[:, 2], rec[:, 3], rec[:, 4]
    tm = 0.5 * (t[1:] + t[:-1])
    a = np.diff(vy) / np.diff(t)
    vym = 0.5 * (vy[1:] + vy[:-1])
    F = m * (a + G0 * (1 + gam * np.sin(W.OM * tm))) + D_air * vym
    F = np.where(F > 0.05 * m * G0 * 0, F, F)    # keep raw (noise ~ 1e-3 m g)
    sel = tm > late * T_run
    ph = (tm[sel] % W.TF) / W.TF
    b = np.minimum((ph * NBIN).astype(int), NBIN - 1)
    Fb = np.bincount(b, weights=F[sel], minlength=NBIN) / np.maximum(
        np.bincount(b, minlength=NBIN), 1)
    tt = (np.arange(NBIN) + 0.5) / NBIN * W.TF
    Fb = np.clip(Fb, 0.0, None)
    # onset phases
    on = r["on_c"]
    on = on[on > late * T_run]
    phs = (W.OM * on) % (2 * np.pi)
    z = np.mean(np.exp(1j * phs))
    # net speed
    selr = t > late * T_run
    v_net = (x[selr][-1] - x[selr][0]) / (t[selr][-1] - t[selr][0])
    # how periodic is the fold?  2T-folded profile vs per-cycle spread
    return dict(file=os.path.basename(path), gamma=gam, frac=gam / W.GAMMA_F,
                frac_sweep=float(r["frac"]), m=m, R=R, load=load, D_air=D_air,
                tt=tt, F=Fb, Fmean=float(Fb.mean()), mg=m * G0,
                ph_on=float(np.angle(z) % (2 * np.pi)), ph_R=float(np.abs(z)),
                v_net=float(v_net), s=float(r["s"]), t_c=float(r["t_c"]),
                zeta=float(r["zeta"]))


def main(pattern="R0.035_tc4.5_z0.20_f*_c*.npz"):
    out = {}
    for p in sorted(glob.glob(os.path.join(_SWEEP, "runs", pattern))):
        base = os.path.basename(p)
        if any(tag in base for tag in ("_vx", "_dx", "_L48", "_T30")):
            continue
        d = profile(p)
        out[base] = d
        print(f"{base:42s} G/GF={d['frac']:.3f} <F>/mg={d['Fmean']/d['mg']:.3f} "
              f"ph_on={d['ph_on']:.2f} R={d['ph_R']:.2f} v={d['v_net']:+.3f}")
    np.savez(os.path.join(_HERE, "free_profiles.npz"), runs=np.array([out], dtype=object))
    return out


if __name__ == "__main__":
    main(*sys.argv[1:])
