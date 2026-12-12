"""
Steps 3-5: steady walking speed u(Gam) from the exact steady-state balance

    c_eff u = qbar f(u),   f(u) = -<w(t) S_u(t)>_{2T}  for unit-mean line load,

for each loading/impact model.  All roots u > 0 are found on a u grid and
refined; a root is stable if h(u) = qbar f(u) - c_eff u crosses downward.

Constants (CGS):
  m3 = 4/3 pi R^3 rho (3D drop), m_cyl = rho pi R^2 (per length)
  Nachbin   : qbar = 2 m3 g/(pi R) [1D], m3 g/W [1D, channel], m3 g [2D]; c_eff = 0.01
  free model: c_d = 0.17 sqrt(rho R/sigma);
              cyl : qbar = m_cyl g,  c_eff = c_d + 3 pi mu_a/(m_cyl g)
              chan: qbar = m3 g / W, c_eff = c_d + 6 pi mu_a R/(m3 g)
              2D  : qbar = m3 g,     c_eff = c_d + 6 pi mu_a R/(m3 g)
Usage: python speeds.py CASE [CASE ...]   -> speeds_<CASE>.npz
"""
import os
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np                                                       # noqa: E402
from scipy.optimize import brentq                                        # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import wtheory as W                                                      # noqa: E402

R, RHO, G0, SIG = W.R, W.RHO, W.G0, W.SIG
MU_A = 1.81e-4
S_GAUSS = 0.046875
WCH = 1.5 * W.LAMBDA_F
M3 = 4 / 3 * np.pi * R ** 3 * RHO
MCYL = RHO * np.pi * R ** 2
C_D = 0.17 * np.sqrt(RHO * R / SIG)
LOAD = {
    "N1D": (2 * M3 * G0 / (np.pi * R), 0.01),
    "N1Dw": (M3 * G0 / WCH, 0.01),
    "N2D": (M3 * G0, 0.01),
    "C1D": (MCYL * G0, C_D + 3 * np.pi * MU_A / (MCYL * G0)),
    "C1Dw": (M3 * G0 / WCH, C_D + 6 * np.pi * MU_A * R / (M3 * G0)),
    "C2D": (M3 * G0, C_D + 6 * np.pi * MU_A * R / (M3 * G0)),
}
UGRID = np.array([0.02, 0.06, 0.12, 0.2, 0.3, 0.45, 0.65, 0.9, 1.2, 1.6, 2.1, 2.7,
                  3.4, 4.3, 5.5, 7.0])
UGRID2D = np.array([0.03, 0.15, 0.35, 0.65, 1.0, 1.5, 2.1, 2.9, 4.0, 5.5])


def footprint(kind, k):
    return {"tophat": W.g_tophat1d(k, R), "disc": W.g_disc2d(k, R),
            "gauss": W.g_gauss(k, S_GAUSS)}[kind]


def solve_u(q, gam, dim, foot, qbar, ceff, k, wk, ugrid, ntheta=16):
    g = footprint(foot, k)

    def f(u):
        return W.wave_force(u, q, gam, dim=dim, k=k, wk=wk, gp=g, gr=g,
                            ntheta=(4 if u < 0.05 else ntheta))[0]

    fp0 = f(1e-3) / 1e-3
    hs = np.array([qbar * f(u) - ceff * u for u in ugrid])
    roots = []
    h_prev, u_prev = qbar * fp0 * 1e-3 - ceff * 1e-3, 1e-3
    for u, h in zip(ugrid, hs):
        if np.sign(h) != np.sign(h_prev):
            r = brentq(lambda uu: qbar * f(uu) - ceff * uu, u_prev, u, xtol=2e-3)
            roots.append((r, h < h_prev))        # stable if crossing downward
        h_prev, u_prev = h, u
    return fp0, hs, roots


def measured_profiles():
    d = np.load(os.path.join(_HERE, "free_profiles.npz"), allow_pickle=True)["runs"][0]
    return d


def run_case(case):
    k, wk = W.kgrid()
    out = {}
    t0 = time.time()
    if case in ("N1D", "N1Dw", "N2D"):
        dim = 2 if case == "N2D" else 1
        foot = "disc" if dim == 2 else "tophat"
        qbar, ceff = LOAD[case]
        q = W.halfsine(0.0, W.T / 2)
        fr_list = ([0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98] if dim == 1
                   else [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98])
        if case == "N1Dw":
            fr_list = [0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99]
        ug = UGRID if dim == 1 else UGRID2D
        for fr in fr_list:
            fp0, hs, roots = solve_u(q, fr * W.GAMMA_F_CONT, dim, foot, qbar, ceff, k, wk, ug)
            out[fr] = dict(fp0=fp0, hs=hs, roots=roots, ugrid=ug)
            print(f"[{case}] {fr:.3f}  qbar f'(0)/c = {qbar*fp0/ceff:.3f}  roots = "
                  f"{[(round(r, 3), s) for r, s in roots]}  wall {time.time()-t0:.0f}s",
                  flush=True)
    elif case.startswith("C") and case.endswith("_meas"):
        base = case[:-5]                         # C1D, C1Dw, C2D
        dim = 2 if base == "C2D" else 1
        qbar, ceff = LOAD[base]
        ug = UGRID if dim == 1 else UGRID2D
        prof = measured_profiles()
        for name, p in sorted(prof.items(), key=lambda kv: kv[1]["frac"]):
            if p["load"] != "cyl" or p["ph_R"] < 0.5:
                continue
            sub = os.environ.get("MEAS_FRACS")
            if sub and not any(abs(p["frac_sweep"] - float(x)) < 1e-6 for x in sub.split(",")):
                continue
            q = W.sampled(p["tt"], p["F"] / p["Fmean"])
            fp0, hs, roots = solve_u(q, p["gamma"], dim, "gauss", qbar, ceff, k, wk, ug)
            out[name] = dict(fp0=fp0, hs=hs, roots=roots, ugrid=ug, frac=p["frac"],
                             ph_on=p["ph_on"], ph_R=p["ph_R"], v_meas=p["v_net"])
            print(f"[{case}] {name} G/GF={p['frac']:.3f} ph={p['ph_on']:.2f} "
                  f"qbar f'(0)/c = {qbar*fp0/ceff:.3f} roots = "
                  f"{[(round(r, 3), s) for r, s in roots]}  v_meas = {p['v_net']:+.3f}  "
                  f"wall {time.time()-t0:.0f}s", flush=True)
    elif case.startswith("C1Dfix") or case == "C1Dlow" or case.startswith("C2Dfix"):
        # C1Dfix0.700: hold the measured 0.700 profile fixed and vary Gam;
        # C1Dlow: the non-(2,1) low-Gam runs (2,2)/(4,3) folded on 2T (approx.)
        dim = 2 if case.startswith("C2D") else 1
        qbar, ceff = LOAD["C2D" if dim == 2 else "C1D"]
        prof = measured_profiles()
        ug = UGRID if dim == 1 else UGRID2D
        if case == "C1Dlow":
            items = [(nm, p, p["gamma"]) for nm, p in prof.items()
                     if p["load"] == "cyl" and p["frac"] < 0.67]
        else:
            fx = float(case[6:])
            nm0 = [nm for nm, p in prof.items() if p["load"] == "cyl"
                   and abs(p["frac_sweep"] - fx) < 1e-6][0]
            fr_list = ([0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95] if dim == 1
                       else [0.8, 0.85, 0.9, 0.95, 0.98])
            items = [(f"{nm0}@{fr}", prof[nm0], fr * W.GAMMA_F_CONT) for fr in fr_list]
        for name, p, gam in sorted(items, key=lambda it: it[2]):
            q = W.sampled(p["tt"], p["F"] / p["Fmean"])
            fp0, hs, roots = solve_u(q, gam, dim, "gauss", qbar, ceff, k, wk, ug)
            out[name] = dict(fp0=fp0, hs=hs, roots=roots, ugrid=ug, frac=gam / W.GAMMA_F_CONT,
                             ph_on=p["ph_on"], v_meas=p["v_net"])
            print(f"[{case}] {name} G/GF={gam / W.GAMMA_F_CONT:.3f} "
                  f"qbar f'(0)/c = {qbar*fp0/ceff:.3f} roots = "
                  f"{[(round(r, 3), s) for r, s in roots]}  wall {time.time()-t0:.0f}s",
                  flush=True)
    elif case.startswith("C1Dphi") or case.startswith("C2Dphi"):
        # fixed half-sine phase, tc = 4.5 ms, cyl (1D) or 3D (2D) loading
        dim = 2 if case.startswith("C2D") else 1
        ph = float(case[6:])
        qbar, ceff = LOAD["C2D" if dim == 2 else "C1D"]
        q = W.halfsine(ph, 4.5e-3)
        fr_list = ([0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98] if dim == 1
                   else [0.75, 0.8, 0.85, 0.9, 0.95, 0.98])
        ug = UGRID if dim == 1 else UGRID2D
        for fr in fr_list:
            fp0, hs, roots = solve_u(q, fr * W.GAMMA_F_CONT, dim, "gauss", qbar, ceff, k, wk, ug)
            out[fr] = dict(fp0=fp0, hs=hs, roots=roots, ugrid=ug)
            print(f"[{case}] {fr:.3f}  qbar f'(0)/c = {qbar*fp0/ceff:.3f}  roots = "
                  f"{[(round(r, 3), s) for r, s in roots]}  wall {time.time()-t0:.0f}s",
                  flush=True)
    else:
        raise ValueError(case)
    np.savez(os.path.join(_HERE, f"speeds_{case}.npz"), res=np.array([out], dtype=object))


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run_case(c)
