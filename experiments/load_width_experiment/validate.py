"""
Step 6: theory vs direct simulation (sim_prescribed.py) for Nachbin's
prescribed pulse on the flat bath.  Theory evaluated both in the continuum and
as the exact box-mode sum of the simulated box (L = 24, N = 768, sinc(kR)
footprint on modes 1..N/2-1), so theory-sim differences isolate the
constant-u (no intra-bounce velocity modulation) and time-step errors.
Writes validate.npz, validate.png/pdf.
"""
import glob
import os
import sys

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
import speeds as SP                                                      # noqa: E402

L, N = 24.0, 768


def box_theory(fr, lam):
    kb = 2 * np.pi * np.arange(1, N // 2) / L
    g = W.g_tophat1d(kb, W.R)
    qbar, ceff = SP.LOAD["N1D" if lam == "N" else "N1Dw"]
    q = W.halfsine(0.0, W.T / 2)

    def h(u):
        return qbar * W.wave_force(u, q, fr * W.GAMMA_F_CONT, dim=1, k=kb, wk=None, gp=g,
                                   gr=g, box=L)[0] - ceff * u
    fp = h(1e-3) / 1e-3 + ceff
    if fp <= ceff:
        return 0.0, qbar * 0 + fp / ceff
    ug = np.array([0.05, 0.2, 0.5, 1.0, 1.6, 2.3, 3.0, 3.8, 5.0])
    hv = [h(u) for u in ug]
    for i in range(len(ug)):
        if hv[i] < 0:
            lo = 1e-3 if i == 0 else ug[i - 1]
            return brentq(h, lo, ug[i], xtol=2e-3), fp / ceff
    return np.nan, fp / ceff


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(_HERE, "sim_*.npz"))):
        d = np.load(p)
        if float(d["T"]) < 10:
            continue
        fr, lam = float(d["frac"]), str(d["lam"])
        ub, ratio = box_theory(fr, lam)
        rows.append((fr, lam, str(d["foot"]), float(d["v0"]), float(d["u"]), ub, ratio))
        print(f"{os.path.basename(p):44s} G/GF={fr:.3f} lam={lam} foot={d['foot']} "
              f"v0={float(d['v0']):g}  u_sim={float(d['u']):+.3f}  u_theory(box)={ub:.3f}  "
              f"qbar f'(0)/c(box)={ratio:.3f}", flush=True)
    np.save(os.path.join(_HERE, "validate_rows.npy"), np.array(rows, dtype=object))


if __name__ == "__main__":
    main()
