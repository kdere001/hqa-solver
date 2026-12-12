"""
Walking-threshold scan: f'(0) = dFw/du at u = 0 (unit-mean load) on a grid of
(impact onset phase phi_on, Gam/Gam_F) for half-sine contacts, in 1D and 2D.

    combo A: 1D, top-hat |x|<R spread+read, half-sine Tc = T/2  (Nachbin pulse)
    combo B: 2D, disc r<R spread+read,      half-sine Tc = T/2
    combo C: 1D, Gaussian s = 0.046875,     half-sine tc = 4.5 ms (free-model-like)
    combo D: 2D, Gaussian s = 0.046875,     half-sine tc = 4.5 ms

Threshold for a given loading:  qbar * f'(0; Gam, phi) = c_eff.
Usage: python scan.py A C     (one process)   -> scan_<combo>.npz
"""
import os
import sys
import time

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
import wtheory as W                                                      # noqa: E402

S_GAUSS = 0.046875
PHIS = np.linspace(0, 2 * np.pi, 24, endpoint=False)
FRACS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85,
                  0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995])
U_LIN = 1e-3


def combo(name):
    k, wk = W.kgrid()
    if name == "A":
        return 1, W.g_tophat1d(k, W.R), W.T / 2, k, wk
    if name == "B":
        return 2, W.g_disc2d(k, W.R), W.T / 2, k, wk
    if name == "C":
        return 1, W.g_gauss(k, S_GAUSS), 4.5e-3, k, wk
    if name == "D":
        return 2, W.g_gauss(k, S_GAUSS), 4.5e-3, k, wk
    raise ValueError(name)


def run(name):
    dim, g, tc, k, wk = combo(name)
    out = np.full((PHIS.size, FRACS.size), np.nan)
    t0 = time.time()
    for i, ph in enumerate(PHIS):
        q = W.halfsine(ph, tc)
        for j, fr in enumerate(FRACS):
            Fw = W.wave_force(U_LIN, q, fr * W.GAMMA_F_CONT, dim=dim, k=k, wk=wk,
                              gp=g, gr=g, ntheta=4)[0]
            out[i, j] = Fw / U_LIN
        print(f"[{name}] phi={ph:.2f}  fprime(0.8)={out[i, FRACS.tolist().index(0.8)]:+.4e}"
              f"  wall {time.time() - t0:.0f}s", flush=True)
    np.savez(os.path.join(_HERE, f"scan_{name}.npz"), phis=PHIS, fracs=FRACS, fp=out,
             dim=dim, tc=tc, gammaF=W.GAMMA_F_CONT)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
