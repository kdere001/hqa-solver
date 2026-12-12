"""Figures: regime strips (fig_regimes) and sensitivity tiles (fig_sensitivity)."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
from matplotlib.patches import Patch                                     # noqa: E402
import numpy as np                                                      # noqa: E402

import phys                                                             # noqa: E402
import summary as sm                                                    # noqa: E402

HERE = phys.HERE
COL = {"(1,1)": "#2a78d6", "(2,2)": "#eb6834", "(2,1)": "#1baf7a",
       "other": "#6250d6", "irr": "#b9b8b2"}
NAMES = {"(1,1)": "(1,1)", "(2,2)": "(2,2)", "(2,1)": "(2,1)",
         "other": "other periodic", "irr": "irregular / chaotic"}


def cat(lab):
    lab = lab.replace("~", "")
    if lab.startswith("(2,1)"):
        return "(2,1)"
    if lab in ("(1,1)", "(2,2)"):
        return lab
    if lab.startswith("("):
        return "other"
    return "irr"


def pin_series(name):
    rs = sm.pin_rows(name)
    return [(r["frac"], cat(sm.catr(r)), sm.catr(r), False) for r in rs]


def flat_series(rows):
    return [(a["frac"], cat(a["regime"]), a["regime"], a["walking"]) for a in
            sorted(rows, key=lambda a: a["frac"])]


def strip(ax, y, ser, label):
    fr = np.array([s[0] for s in ser])
    if fr.size == 0:
        return
    edges = np.concatenate([[fr[0] - 0.005], 0.5 * (fr[1:] + fr[:-1]), [fr[-1] + 0.005]])
    for (f, c, lab, w), a, b in zip(ser, edges[:-1], edges[1:]):
        ax.add_patch(plt.Rectangle((a, y - 0.36), b - a, 0.72, facecolor=COL[c], lw=0,
                                   hatch="////" if "~" in lab else None, edgecolor="#ffffff"))
        if w:
            ax.plot(f, y, marker="v", ms=5, color="#0b0b0b")
    ax.text(0.285, y, label, ha="right", va="center", fontsize=8, color="#0b0b0b")


def flat_by(load, tc, z, L=24.0, smode="R"):
    rows = [a for a in FLAT if a["load"] == load and a["smode"] == smode and a["L"] == L
            and abs(a["t_c"] * 1e3 - tc) < 0.01 and abs(a["zeta"] - z) < 0.002]
    return flat_series(rows)


def fig_regimes():
    P = phys.P
    cy, sp = P["cyl"], P["sph"]
    rows = [
        ("EXPERIMENT 2D (Wind-Willassen 2013)", None),
        ("2D axi, pinned, sphere law 1.56 ms/0.41", pin_series("B_axi")),
        ("1D line, pinned, cylinder law 1.80/0.37", pin_series("B_line")),
        ("1D line, pinned, F/W + sphere law", pin_series("B_linech")),
        ("1D free, cylinder law (A1)", flat_by("cyl", cy["t_c"] * 1e3, cy["zeta"])),
        ("1D free, F/W + sphere law (A2)", flat_by("chan", sp["t_c"] * 1e3, sp["zeta"])),
        ("1D free, cyl law, old s=1.34R", flat_by("cyl", cy["t_c"] * 1e3, cy["zeta"], smode="old")),
        ("-- variant: modal mass --", "sep"),
        ("2D axi pinned  2.85 ms/0.22", pin_series("V_axi_modal")),
        ("1D line pinned 2.55 ms/0.26", pin_series("V_line_modal")),
        ("1D line pinned F/W 2.85 ms/0.22", pin_series("V_linech_modal")),
        ("1D free cyl    2.55 ms/0.26", flat_by("cyl", cy["t_c_modal"] * 1e3, round(cy["zeta_modal"], 4))),
        ("1D free F/W    2.85 ms/0.22", flat_by("chan", sp["t_c_modal"] * 1e3, round(sp["zeta_modal"], 4))),
        ("-- variant: static drop compliance --", "sep"),
        ("2D axi pinned  4.90 ms/0.41", pin_series("V_axi_static")),
        ("1D line pinned 3.82 ms/0.37", pin_series("V_line_static")),
        ("1D line pinned F/W 4.90 ms/0.41", pin_series("V_linech_static")),
        ("1D free cyl    3.82 ms/0.37", flat_by("cyl", 3.8237, round(cy["zeta"], 4))),
        ("1D free F/W    4.90 ms/0.41", flat_by("chan", 4.896, round(sp["zeta"], 4))),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 0.36 * len(rows) + 1.3))
    n = len(rows)
    for i, (lab, ser) in enumerate(rows):
        y = n - 1 - i
        if ser is None:
            ax.add_patch(plt.Rectangle((0.30, y - 0.36), 0.29, 0.72, color=COL["(1,1)"], alpha=0.35, lw=0))
            ax.add_patch(plt.Rectangle((0.59, y - 0.36), 0.41, 0.72, color=COL["(2,1)"], lw=0))
            ax.plot([0.85, 0.95], [y, y], color="#0b0b0b", lw=2)
            ax.text(0.90, y + 0.12, "walking", ha="center", va="bottom", fontsize=7)
            ax.text(0.45, y, "(1,1)->(2,2)", ha="center", va="center", fontsize=7)
            ax.text(0.285, y, lab, ha="right", va="center", fontsize=8, weight="bold")
        elif ser == "sep":
            ax.text(0.285, y, lab, ha="right", va="center", fontsize=8, style="italic", color="#52514e")
        else:
            strip(ax, y, ser, lab)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([])
    ax.set_xticks(np.arange(0.3, 1.01, 0.1))
    ax.set_xlabel(r"$\Gamma/\Gamma_F$")
    for sp_ in ("left", "right", "top"):
        ax.spines[sp_].set_visible(False)
    ax.axvline(0.59, color="#52514e", lw=0.6, ls=":")
    h = [Patch(color=COL[k], label=NAMES[k]) for k in COL]
    h.append(Patch(facecolor="#b9b8b2", hatch="////", edgecolor="#ffffff", label="~ phase not locked"))
    h.append(plt.Line2D([], [], marker="v", ls="", color="#0b0b0b", label="free drop walks"))
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.62, -0.09), ncol=7, fontsize=7, frameon=False)
    ax.set_title("Parameter-free contact law: bouncing mode vs drive (silicone 20 cS, 80 Hz, R = 0.35 mm)",
                 fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"fig_regimes.{ext}"), dpi=180)


def fig_sens():
    P = phys.P
    geoms = [("2D axi pinned (sphere law)", "axi", None, P["sph"]),
             ("1D line pinned (cyl law)", "line", None, P["cyl"]),
             ("1D line pinned F/W (sphere law)", "linech", None, P["sph"]),
             ("1D free cyl (cyl law)", None, "cyl", P["cyl"]),
             ("1D free F/W (sphere law)", None, "chan", P["sph"])]
    G = (0.60, 0.75, 0.90)
    fig, axs = plt.subplots(1, len(geoms), figsize=(3.0 * len(geoms), 3.2))
    for ax, (title, pg, fl, q) in zip(axs, geoms):
        for ia, a in enumerate((0.7, 1.0, 1.3)):
            for ib, b in enumerate((0.7, 1.0, 1.3)):
                for ig, g in enumerate(G):
                    if pg:
                        name = f"B_{pg}" if (a == 1.0 and b == 1.0) else f"C_{pg}_t{a}_z{b}"
                        try:
                            rr = sorted(sm.pin_rows(name), key=lambda r: abs(r["frac"] - g))[:1]
                        except FileNotFoundError:
                            rr = []
                        lab = sm.catr(rr[0]) if rr else None
                        walk = False
                    else:
                        rr = [x for x in FLAT if x["load"] == fl and x["L"] == 12.0
                              and abs(x["frac"] - g) < 1e-3
                              and abs(x["t_c"] - a * q["t_c"]) < 2e-6
                              and abs(x["zeta"] - b * q["zeta"]) < 2e-3]
                        lab = rr[0]["regime"] if rr else None
                        walk = rr[0]["walking"] if rr else False
                    x0 = ib * 3.3 + ig
                    y0 = ia
                    c = COL[cat(lab)] if lab else "#ffffff"
                    ax.add_patch(plt.Rectangle((x0, y0), 0.95, 0.9, color=c, lw=0))
                    if lab:
                        ax.text(x0 + 0.47, y0 + 0.45, lab.replace("~", "~\n").replace("chaos", "ch")[:7],
                                ha="center", va="center", fontsize=5.5)
                    if walk:
                        ax.plot(x0 + 0.85, y0 + 0.8, marker="v", ms=3, color="#0b0b0b")
        ax.set_xlim(-0.2, 9.9)
        ax.set_ylim(-0.1, 3.0)
        ax.set_yticks([0.45, 1.45, 2.45])
        ax.set_yticklabels([f"t_c x{a}" for a in (0.7, 1.0, 1.3)], fontsize=7)
        ax.set_xticks([1.5, 4.8, 8.1])
        ax.set_xticklabels([f"zeta x{b}" for b in (0.7, 1.0, 1.3)], fontsize=7)
        ax.set_title(title, fontsize=8)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.tick_params(length=0)
    h = [Patch(color=COL[k], label=NAMES[k]) for k in COL]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.suptitle("Sensitivity: +-30% in t_c and zeta around the physical point (centre block); "
                 "each block = G/GF 0.60 | 0.75 | 0.90", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"fig_sensitivity.{ext}"), dpi=180)


if __name__ == "__main__":
    FLAT = sm.flat_rows()
    fig_regimes()
    fig_sens()
