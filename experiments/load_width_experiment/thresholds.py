"""
Gam_W(phi) from the scan tables:  qbar f'(0; Gam, phi) = c_eff  (log-interp in Gam).
Prints the table and writes thresholds.npz + thresholds.png/pdf.
"""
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
import speeds as SP                                                       # noqa: E402
import wtheory as W                                                       # noqa: E402

PAIRS = {  # label: (scan combo, loading key, contact duration for phi_mid)
    "1D Nachbin load 2F/(piR), Tc=T/2": ("A", "N1D", W.T / 2),
    "1D channel load F/W, Tc=T/2": ("A", "N1Dw", W.T / 2),
    "2D point load, Tc=T/2": ("B", "N2D", W.T / 2),
    "1D cylinder (free), tc=4.5ms": ("C", "C1D", 4.5e-3),
    "1D channel F/W (free), tc=4.5ms": ("C", "C1Dw", 4.5e-3),
    "2D point (free drag), tc=4.5ms": ("D", "C2D", 4.5e-3),
}


def gw_of(fp, fr, qbar, ceff):
    r = qbar * fp / ceff - 1.0
    idx = np.where((r[:-1] < 0) & (r[1:] >= 0))[0]
    if idx.size == 0:
        return np.nan if r[-1] < 0 else fr[0]
    j = idx[0]
    return fr[j] + (fr[j + 1] - fr[j]) * (-r[j]) / (r[j + 1] - r[j])


def main():
    res = {}
    for lab, (cb, ld, tc) in PAIRS.items():
        p = os.path.join(_HERE, f"scan_{cb}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p)
        qbar, ceff = SP.LOAD[ld]
        gw = np.array([gw_of(d["fp"][i], d["fracs"], qbar, ceff) for i in range(d["phis"].size)])
        res[lab] = (d["phis"], gw, tc)
        print(f"\n{lab}:  qbar = {qbar:.4g}, c_eff = {ceff:.4g}")
        for ph, g in zip(d["phis"], gw):
            print(f"   phi_on={ph:4.2f}  phi_mid={(ph + W.OM * tc / 2) % (2*np.pi):4.2f}  "
                  f"Gam_W/Gam_F = {g:.3f}")
    np.savez(os.path.join(_HERE, "thresholds.npz"),
             **{lab: np.vstack([v[0], v[1]]) for lab, v in res.items()})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for lab, (ph, gw, tc) in res.items():
        a = ax[0] if "T/2" in lab else ax[1]
        ls = "--" if "2D" in lab else "-"
        a.plot(ph, gw, ls, marker="o", ms=3, label=lab)
    ax[0].set_title("Nachbin half-sine pulse, Tc = T_F/4")
    ax[1].set_title("free-model-like half-sine, tc = 4.5 ms, MB drag")
    for a in ax:
        a.set_xlabel(r"contact onset phase $\phi_{on}$ (rad), $g=g_0(1+\Gamma\sin\phi)$")
        a.set_ylim(0.3, 1.0)
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    ax[0].set_ylabel(r"walking threshold $\Gamma_W/\Gamma_F$ (blank: no walking)")
    # free model: equivalent half-sine onset = measured force-centroid phase - Om tc/2
    # (red: 0.68-0.72 Gam_F runs, centroid 1.86-1.94; purple: 0.78-0.86, centroid 2.92-3.03)
    for ph in (1.86, 1.94):
        ax[1].axvline(ph - 1.131, color="C3", lw=1.0, alpha=0.7)
    for ph in (2.92, 3.03):
        ax[1].axvline(ph - 1.131, color="C4", lw=1.0, alpha=0.7)
    ax[1].text(0.05, 0.31, "red/purple lines: free model 0.68-0.72 / 0.78-0.86 Γ_F\n"
               "(force-centroid phase - Ω t_c/2)", fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(_HERE, f"thresholds.{ext}"), dpi=130)


if __name__ == "__main__":
    main()
