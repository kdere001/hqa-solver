"""
Figures for the capped-power-law negative result.

  fig_force_law    WHY it fails, and that the failure is a category property.
                   Panel (a) is the whole argument in one picture: where each
                   law crosses the droplet's weight, and from which side.  A
                   decaying law crosses from ABOVE, so its resting state is
                   unstable and any impact deeper than the crossing is
                   unrecoverable.  Panel (b) asks whether a (n, delta_c) can be
                   chosen to put that crossing out of reach -- it cannot.

  fig_modes        WHAT it cost, against Bush's bouncing-mode diagram.
                   The capped law's one genuine win and its disqualifying loss
                   are visible side by side.

Panel (a) and (b) are analytic -- they need no sweep.  fig_modes reads the
.npz written by force_law.py.

Run:  python experiments/force_law_experiment/force_law.py --law all   # writes the npz
      python experiments/force_law_experiment/plot_force_law.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from force_law import build, M_DROP, R, H0, GAMMA_F, DELTA_IMPACT  # noqa: E402

MG = M_DROP * 981.0           # droplet weight per unit length, dyn/cm
DELTA_C = 50e-4               # cm, the crossover depth used throughout
LAWCOL = {"linear": "tab:blue", 0.5: "tab:orange", 1.5: "tab:red"}


def setup():
    """Pull the actual k and F_max out of the model, rather than re-deriving
    them here and risking a figure that disagrees with the run."""
    _, _, lin = build(0.0, "linear")
    _, _, cap = build(0.0, "capped", n=0.5, delta_c=DELTA_C)
    return lin.k, cap.F_max


def _impact_range():
    """The band of penetration depths the droplet actually reaches.

    Measured from the linear sweep when it exists -- the linear spring is the
    reference law, and its dmax is what the solver really does -- falling back
    to the single recorded value otherwise.
    """
    path = os.path.join(_HERE, "sweep_linear.npz")
    if os.path.exists(path):
        dm = np.load(path, allow_pickle=False)["dmax"]
        return dm.min(), dm.max(), (f"depths reached in the sweep: "
                                    f"{dm.min()*1e4:.0f}–{dm.max()*1e4:.0f} µm")
    return DELTA_IMPACT, 4e-1, f"deeper than a typical {DELTA_IMPACT*1e4:.0f} µm impact"


def delta_eq(n, F_max, delta_c=DELTA_C):
    """Where a decaying law balances gravity:  F(delta_eq) = mg."""
    return delta_c * (F_max / MG) ** (1.0 / n)


# -------------------------------------------- fig 1(a): the force curves ----

def _panel_curves(ax, k, F_max):
    d = np.logspace(np.log10(2e-4), np.log10(4e-1), 800)      # cm
    dum = d * 1e4                                              # um

    ax.loglog(dum, k * d, color=LAWCOL["linear"], lw=2.0,
              label=r"linear  $F = k\delta$")
    for n in (0.5, 1.5):
        F = np.where(d <= DELTA_C, F_max, F_max * (d / DELTA_C) ** (-n))
        ax.loglog(dum, F, color=LAWCOL[n], lw=2.0,
                  label=rf"capped  $n={n}$")

    ax.axhline(MG, color="0.25", lw=1.3, ls="--")
    ax.text(2.3e2, MG * 1.12, r"droplet weight $mg$", fontsize=8.5,
            color="0.25")
    ax.axvline(DELTA_C * 1e4, color="0.6", lw=1.0, ls=":")
    ax.text(DELTA_C * 1e4 * 1.1, 1.3e2, r"$\delta_c$", fontsize=9,
            color="0.45")

    # the crossings, and -- the whole point -- which side they are crossed from
    ax.plot(MG / k * 1e4, MG, "o", ms=8, color=LAWCOL["linear"],
            mec="white", mew=1.3, zorder=6)
    ax.annotate(r"$\delta_{eq}$ = " + f"{MG/k*1e4:.0f} µm",
                xy=(MG / k * 1e4, MG), xytext=(4.2, 0.9),
                fontsize=8, color=LAWCOL["linear"], ha="center",
                arrowprops=dict(arrowstyle="-", color=LAWCOL["linear"],
                                lw=0.8, alpha=0.6))
    for n, ytext in ((1.5, 0.30), (0.5, 0.80)):
        de = delta_eq(n, F_max)
        ax.plot(de * 1e4, MG, "o", ms=8, color=LAWCOL[n], mec="white",
                mew=1.3, zorder=6)
        ax.annotate(r"$\delta_{eq}$ = " + f"{de*1e4:.0f} µm",
                    xy=(de * 1e4, MG), xytext=(de * 1e4, ytext),
                    fontsize=8, color=LAWCOL[n], ha="center",
                    arrowprops=dict(arrowstyle="-", color=LAWCOL[n], lw=0.8,
                                    alpha=0.6))

    # the depths impacts actually reach, so the reader can see the crossings
    # are not hypothetical.  Measured where possible rather than assumed.
    lo, hi, src = _impact_range()
    ax.axvspan(lo * 1e4, hi * 1e4, color="0.90", zorder=0)
    ax.text(np.sqrt(lo * hi) * 1e4, 1.35e-1, src, fontsize=7.8, color="0.45",
            ha="center")

    # what happens past the crossing, written on the curves themselves
    ax.text(2.0e3, 2.1e3, "$F>mg$\npushed back", fontsize=8.3,
            color=LAWCOL["linear"], ha="center", va="top", weight="bold")
    ax.text(2.1e3, 0.52, "$F<mg$\nsinks", fontsize=8.3, color=LAWCOL[1.5],
            ha="center", va="top", weight="bold")

    ax.set_xlim(2, 4e3); ax.set_ylim(1e-1, 3e3)
    ax.set_xlabel(r"penetration depth $\delta$  [µm]")
    ax.set_ylabel(r"contact force $F$  [dyn/cm]")
    ax.set_title("(a)  which side of $mg$ the law is crossed from\n"
                 r"$dF/d\delta>0$ catches the droplet;  $dF/d\delta<0$ loses it",
                 fontsize=10, loc="left")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8.5, loc="lower left")


# ------------------------------------- fig 1(b): can it be tuned away? ------

def _panel_map(ax, F_max):
    ns = np.logspace(np.log10(0.2), np.log10(4.0), 240)
    dcs = np.logspace(np.log10(10e-4), np.log10(400e-4), 240)
    Nn, Dc = np.meshgrid(ns, dcs, indexing="ij")
    DE = Dc * (F_max / MG) ** (1.0 / Nn) * 1e4                 # um

    im = ax.pcolormesh(ns, dcs * 1e4, DE.T, norm=LogNorm(vmin=30, vmax=3e4),
                       cmap="viridis", shading="gouraud")
    cb = plt.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(r"$\delta_{eq}$  [µm]", fontsize=9)

    # NOT a single survival line.  The depth an impact reaches grows with the
    # shaking, so the depth a law must survive is a MOVING target -- which is
    # why n=0.5 is safe against a 250 um impact and still sinks above gamma~2.
    ratio = F_max / MG
    for D, ls, lw, nlab in ((250, "-", 2.2, 1.75), (500, "--", 1.2, 1.15),
                            (1000, "--", 1.2, 0.82)):
        # the level curve, in closed form: delta_c = D / ratio**(1/n)
        dc_line = D / ratio ** (1.0 / ns)
        ax.plot(ns, dc_line, color="white", ls=ls, lw=lw, zorder=4)
        ax.text(nlab, D / ratio ** (1.0 / nlab) * 1.06, f"{D:.0f} µm",
                color="white", fontsize=7.5, rotation=38, ha="center",
                va="bottom", zorder=5)

    for n, mk, fate in ((0.5, "o", "sank above\n$\\gamma/g\\approx2.0$"),
                        (1.5, "s", "sank at\nevery $\\gamma$")):
        ax.plot(n, DELTA_C * 1e4, mk, ms=9, color="white", mec="k", mew=1.4,
                zorder=6)
        ax.text(n * 1.14, DELTA_C * 1e4, f"$n={n}$", fontsize=8.5,
                color="white", ha="left", va="center", weight="bold")
        ax.text(n, DELTA_C * 1e4 * 0.62, fate, fontsize=7.6, color="white",
                ha="center", va="top")

    ax.set_xscale("log"); ax.set_yscale("log")
    # the closed-form contours would otherwise autoscale the axes off the map
    ax.set_xlim(ns[0], ns[-1]); ax.set_ylim(dcs[0] * 1e4, dcs[-1] * 1e4)
    ax.set_xticks([0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.set_yticks([10, 25, 50, 100, 200, 400])
    ax.set_yticklabels(["10", "25", "50", "100", "200", "400"])
    ax.set_xlabel(r"decay exponent $n$")
    ax.set_ylabel(r"crossover depth $\delta_c$  [µm]")
    ax.set_title(r"(b)  $\delta_{eq}$ is the deepest survivable impact"
                 "\nand the depth to survive rises with the shaking",
                 fontsize=10, loc="left")


def fig_force_law(stem="fig_force_law"):
    k, F_max = setup()
    fig, ax = plt.subplots(1, 2, figsize=(13.0, 5.4))
    _panel_curves(ax[0], k, F_max)
    _panel_map(ax[1], F_max)
    fig.suptitle("A decaying contact force has an unstable resting state — "
                 "and it cannot be tuned away", fontsize=11.5)
    fig.tight_layout()
    return _write(fig, stem)


# ----------------------------------------- fig 2: bouncing modes vs Bush ----

MODECOL = {"(1,1)": "#4c78a8", "(2,2)": "#59a14f", "(2,1)": "#e15759",
           "(4,3)": "#b07aa1", "(3,3)": "#9c755f", "(3,2)": "#bab0ac",
           "chaos": "#d9d9d9", "no bouncing": "#f2f2f2", "walk": "#f28e2b",
           "coalescence": "#ffffff", "PUNCH": "#4a4a4a"}


def _bands(ax, y, gammas, labels, h=0.62):
    """Draw one row as contiguous coloured bands."""
    g = np.asarray(gammas, float)
    edges = np.empty(g.size + 1)
    edges[1:-1] = 0.5 * (g[1:] + g[:-1])
    edges[0] = g[0] - (edges[1] - g[0])
    edges[-1] = g[-1] + (g[-1] - edges[-2])
    for i, lab in enumerate(labels):
        c = MODECOL.get(lab, "#cccccc")
        ax.add_patch(plt.Rectangle((edges[i], y - h / 2),
                                   edges[i + 1] - edges[i], h,
                                   facecolor=c, edgecolor="none"))


def fig_modes(stem="fig_modes"):
    rows = [("Bush, $V_i\\approx0.65$", "bush", None),
            ("linear spring", "sweep_linear.npz", None),
            ("capped  $n=0.5$", "sweep_capped_n0.5.npz", None),
            ("capped  $n=1.5$", "sweep_capped_n1.5.npz", None)]
    fig, ax = plt.subplots(figsize=(12.4, 4.4))

    ref = np.load(os.path.join(_HERE, "sweep_linear.npz"), allow_pickle=False)
    gam = ref["gamma"]
    ylab = []

    for j, (name, src, _) in enumerate(rows):
        y = len(rows) - 1 - j
        if src == "bush":
            labels = [str(b) for b in ref["bush"]]
        else:
            path = os.path.join(_HERE, src)
            if not os.path.exists(path):
                sys.exit(f"{path} not found -- run force_law.py --law all first.")
            d = np.load(path, allow_pickle=False)
            labels = [str(m) for m in d["mode"]]
        _bands(ax, y, gam, labels)
        ylab.append((y, name))

    # the band walking lives in -- outlined, not shaded, so it stays legible
    # over the pale "chaos" fill underneath it
    lo, hi = 0.79 * GAMMA_F, 1.00 * GAMMA_F
    for xv in (lo, hi):
        ax.axvline(xv, color="k", lw=1.1, ls="--", zorder=5)
    ax.annotate("", xy=(lo, len(rows) - 0.40), xytext=(hi, len(rows) - 0.40),
                arrowprops=dict(arrowstyle="<->", color="k", lw=1.0))
    ax.text(0.5 * (lo + hi), len(rows) - 0.33, "walking band",
            ha="center", va="bottom", fontsize=8.5, color="0.15")

    ax.set_xlim(gam[0] - 0.12, gam[-1] + 0.12)
    ax.set_ylim(-0.72, len(rows) - 0.10)
    ax.set_yticks([y for y, _ in ylab])
    ax.set_yticklabels([n for _, n in ylab], fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(r"shaking amplitude  $\gamma/g$")
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)

    seen = ["(1,1)", "(2,2)", "(2,1)", "(4,3)", "(3,3)", "(3,2)", "walk",
            "coalescence", "chaos", "no bouncing", "PUNCH"]
    ax.legend(handles=[Patch(facecolor=MODECOL[s], edgecolor="0.6",
                             label="sinks (droplet lost)" if s == "PUNCH" else s)
                       for s in seen],
              ncol=6, fontsize=8.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.17), frameon=False)
    ax.set_title("Bouncing modes: the capped law wins one band and loses the "
                 "one that matters", fontsize=11.5)
    fig.tight_layout()
    return _write(fig, stem)


def _write(fig, stem):
    png = os.path.join(_HERE, stem + ".png")
    pdf = os.path.join(_HERE, stem + ".pdf")
    fig.savefig(png, dpi=170, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png}\n  wrote {pdf}")
    return png


if __name__ == "__main__":
    fig_force_law()
    fig_modes()
