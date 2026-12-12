"""Figures speeds.png/pdf (u(Gam): theory vs free-model sweep and vs
prescribed-bounce validation sims) and profiles.png (measured F_N(t))."""
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import wtheory as W                                                      # noqa: E402


def load(case):
    p = os.path.join(_HERE, f"speeds_{case}.npz")
    if not os.path.exists(p):
        return None
    return np.load(p, allow_pickle=True)["res"][0]


def best_root(e):
    st = [r for r, s in e["roots"] if s]
    return max(st) if st else 0.0


def series(case, key_is_frac=True):
    d = load(case)
    if d is None:
        return np.array([]), np.array([])
    xs, us = [], []
    for key, e in d.items():
        fr = float(key) if key_is_frac else float(e["frac"])
        xs.append(fr)
        us.append(best_root(e))
    o = np.argsort(xs)
    return np.array(xs)[o], np.array(us)[o]


def centroid_phase(p):
    th = 2 * np.pi * p["tt"] / W.TF
    z = np.sum(p["F"] * np.exp(1j * th))
    return (2 * (np.angle(z) % (2 * np.pi))) % (2 * np.pi)


def main():
    prof = np.load(os.path.join(_HERE, "free_profiles.npz"), allow_pickle=True)["runs"][0]
    cyl = sorted([p for p in prof.values() if p["load"] == "cyl"], key=lambda p: p["frac"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    a = ax[0]
    a.plot([p["frac"] for p in cyl], [abs(p["v_net"]) for p in cyl], "ks", ms=5,
           label="free-model sweep |v_net| (R=0.035, cyl)")
    x1, u1 = series("C1D_meas", False)
    x2, u2 = series("C1Dlow", False)
    xx = np.concatenate([x2, x1])
    uu = np.concatenate([u2, u1])
    o = np.argsort(xx)
    a.plot(xx[o], uu[o], "o-", color="C3", label="1D theory, measured $F_N(t)$ at each Γ")
    for case, c, lab in (("C1Dfix0.700", "C1", "1D theory, $F_N$ of 0.70 frozen"),
                         ("C1Dfix0.800", "C2", "1D theory, $F_N$ of 0.80 frozen"),
                         ("C2Dfix0.700", "C1", "2D theory, $F_N$ of 0.70 frozen"),
                         ("C2Dfix0.800", "C2", "2D theory, $F_N$ of 0.80 frozen")):
        x, u = series(case, False)
        if x.size:
            a.plot(x, u, "--" if "2D" in case else ":", color=c, marker=".", label=lab)
    x, u = series("C2D_meas", False)
    if x.size:
        a.plot(x, u, "^-", color="C0", label="2D theory, measured $F_N(t)$, 3D load")
    a.set_xlabel(r"$\Gamma/\Gamma_F$")
    a.set_ylabel("walking speed (cm/s)")
    a.set_xlim(0.38, 1.0)
    a.set_title("(a) free model: theory with its own contact profile")
    b = a.twinx()
    b.plot([p["frac"] for p in cyl], [centroid_phase(p) for p in cyl], "x", color="0.5",
           ms=4)
    b.set_ylabel("force-centroid drive phase (rad), grey x", color="0.4")
    b.set_ylim(0, 2 * np.pi)
    a.legend(fontsize=6.5, loc="upper left")
    a = ax[1]
    for case, c, lab in (("N1D", "C3", "1D, Nachbin load 2F/(πR)"),
                         ("N1Dw", "C0", "1D, channel load F/W (W=1.5λ_F)"),
                         ("N2D", "k", "2D, point load (disc R)")):
        x, u = series(case)
        if x.size:
            a.plot(x, u, "-", color=c, marker="o", ms=3, label="theory " + lab)
    rows = np.load(os.path.join(_HERE, "validate_rows.npy"), allow_pickle=True) \
        if os.path.exists(os.path.join(_HERE, "validate_rows.npy")) else []
    for fr, lam, foot, v0, us, ub, ratio in rows:
        c = "C3" if lam == "N" else "C0"
        mk = {"spec": "s", "cells": "D"}[foot]
        a.plot(fr, abs(us), mk, mfc="none", color=c, ms=8 if v0 > 1 else 6)
    a.plot([], [], "s", mfc="none", color="0.3", label="direct sim (spectral footprint)")
    a.plot([], [], "D", mfc="none", color="0.3", label="direct sim (repo cell top-hat)")
    a.set_xlabel(r"$\Gamma/\Gamma_F$")
    a.set_ylabel("walking speed (cm/s)")
    a.set_title("(b) Nachbin prescribed pulse (onset φ=0, Tc=T_F/4, c=0.01)")
    a.set_xlim(0.38, 1.0)
    a.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(_HERE, f"speeds.{ext}"), dpi=130)

    fig, a = plt.subplots(figsize=(7, 4))
    for p in cyl:
        if p["frac"] in () or p["ph_R"] < 0.5:
            continue
        ph = W.OM * p["tt"] / (2 * np.pi)
        a.plot(ph, p["F"] / p["Fmean"], lw=1,
               color=plt.cm.viridis((p["frac"] - 0.6) / 0.3), label=f"{p['frac']:.2f}")
    a.set_xlabel("time / drive period T (0..2 = one Faraday period)")
    a.set_ylabel(r"$F_N/\langle F_N\rangle$")
    a.legend(fontsize=6, ncol=3, title="Γ/Γ_F")
    a.set_title("free model (cyl, R=0.035): contact force folded on 2T")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(_HERE, f"profiles.{ext}"), dpi=130)


if __name__ == "__main__":
    main()
