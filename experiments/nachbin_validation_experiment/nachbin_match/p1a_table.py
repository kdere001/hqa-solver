"""Phase 1a census: classify each single-cavity run and print phase x Gamma maps.

Classes (late windows of the 30 s run):
  EXIT    left the cavity (|x| > 0.5) at some time; 'x' gives where it ended
  static  ptp(25-30 s) < 0.005 cm
  spiral  decaying: ptp(25-30) < 0.7 * ptp(15-20)
  cycle   sustained: ptp(25-30) >= 0.7 * ptp(15-20)
Target (Nachbin 2017): static at 0.811 Gamma_F (4.95/6.1), limit cycle at 0.820 (5.0/6.1).
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def classify(path):
    r = np.load(path)
    t, x = r["t"], r["x"][:, 0]
    a = json.loads(str(r["args"]))
    frac = float(r["gamma"]) / float(r["gamma_F"])

    def ptp(lo, hi):
        m = (t >= lo) & (t < hi)
        return float(np.ptp(x[m]))
    p1, p2 = ptp(15, 20), ptp(25, 30)
    if (~r["inside"][:, 0]).any():
        lab = f"EXIT{x[-1]:+.2f}"
    elif p2 < 0.005:
        lab = "static"
    elif p2 < 0.7 * p1:
        lab = f"spiral{p2:.2f}"
    else:
        m = t >= 15
        y = x[m] - x[m].mean()
        zc = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
        per = np.diff(t[m][zc]).mean() / 0.025 if zc.size > 2 else np.nan
        lab = f"cyc{p2:.2f}/{per:.0f}"
    return a["scheme"], a["phase"], round(frac, 2), lab


def main(fform="2pi2"):
    """fform: 2pi2 (2017 force amplitude, Phase 1a) or 2pi (2026, pi times weaker)."""
    pat = f"fig1_*_N256_nd1_*F_ph*_{fform}_paper_T30.npz"
    rows = [classify(p) for p in sorted(glob.glob(os.path.join(HERE, pat)))]
    print(f"force amplitude: {fform}")
    for sch in ("nachbin", "galerkin"):
        sub = [r for r in rows if r[0] == sch]
        if not sub:
            continue
        phases = sorted({r[1] for r in sub})
        fracs = sorted({r[2] for r in sub})
        d = {(r[1], r[2]): r[3] for r in sub}
        print(f"\n{sch}  (cycNN/PP = ptp cm / period T_F)")
        print(f"{'phase':>6} " + " ".join(f"{f:>13.2f}" for f in fracs))
        for ph in phases:
            print(f"{ph:>6} " + " ".join(f"{d.get((ph, f), '-'):>13}" for f in fracs))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2pi2")
