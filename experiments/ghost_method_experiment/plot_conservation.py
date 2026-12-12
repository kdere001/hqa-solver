"""
Figures for the ghost-surface negative result, built from `conservation.npz`.

Two figures, and they answer different questions:

  fig_ghost_mechanism  WHY the ghost method was attractive and why it fails.
                       Panel (a) is the bookkeeping blow-up that motivated
                       abandoning it even before the physics was measured;
                       panel (b) is E(t), where ghost's failure is visible as
                       a staircase rather than tabulated as an endpoint.

  fig_ghost_measurement  HOW BADLY it fails, and the more useful reading:
                       ghost is the m_a/m -> infinity limit of real, so the
                       question is not "is it wrong" but "how far from that
                       limit are we".  Answer: m_a/m = 2.1.

Run:  python experiments/ghost_method_experiment/conservation.py --all    # writes the npz
      python experiments/ghost_method_experiment/plot_conservation.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

_HERE = os.path.dirname(os.path.abspath(__file__))

MODES = ("real", "ghost")
COL = {"real": "tab:blue", "ghost": "tab:red"}
FLOOR = 1e-16            # machine-precision floor, so the log axes stay readable
MA_OVER_M = 2.12         # the physical value, set by the calibrated kernel width


def load(path=None):
    path = path or os.path.join(_HERE, "conservation.npz")
    if not os.path.exists(path):
        sys.exit(f"{path} not found -- run conservation.py --all first.")
    return np.load(path, allow_pickle=False)


def get(d, mode, label, vx0, field):
    return d[f"{mode}|{label}|{vx0:g}|{field}"]


# ------------------------------------------------- fig 1: the mechanism -----

def _panel_bookkeeping(ax):
    """How many surfaces each method has to carry.  No simulation involved --
    this is the combinatorial argument, drawn."""
    ax.set_title("(a)  surfaces the method must carry", fontsize=10, loc="left")

    # --- ghost: one real surface plus one droplet-free fork PER droplet -----
    ax.text(0.5, 9.35, "ghost surface method", fontsize=9.5, weight="bold",
            ha="center", color="tab:red")
    for row, (nd, tot) in enumerate([(1, 2), (2, 3), (3, 4)]):
        y = 8.1 - 2.45 * row
        ax.text(-0.02, y + 0.52, f"{nd} droplet{'s' if nd > 1 else ''}",
                fontsize=8, ha="left", color="0.3")
        for j in range(tot):
            x = 0.055 + j * 0.115
            lab = "real" if j == 0 else f"no {chr(65 + j - 1)}"
            ax.add_patch(Rectangle((x, y - 0.33), 0.098, 0.72, lw=0.9,
                                   ec="tab:red", fc="#fdeaea"))
            ax.text(x + 0.049, y + 0.03, lab, fontsize=6.4, ha="center",
                    va="center", color="tab:red")
        ax.text(0.055 + tot * 0.115 + 0.012, y + 0.03, f"= {tot}", fontsize=8.5,
                va="center", color="tab:red", weight="bold")
    ax.text(0.5, 1.15, r"$N$ droplets $\rightarrow$ $N+1$ surfaces,"
                       "\nand each pair needs its own bookkeeping",
            fontsize=8, ha="center", color="tab:red")

    # --- kernel: one surface, one Gaussian per droplet ---------------------
    ax.text(1.55, 9.35, "adjoint kernel coupling", fontsize=9.5, weight="bold",
            ha="center", color="tab:blue")
    xs = np.linspace(1.12, 1.98, 400)
    for row, nd in enumerate([1, 2, 3]):
        y = 8.1 - 2.45 * row
        ax.plot(xs, np.full_like(xs, y - 0.33), color="tab:blue", lw=1.3)
        centres = np.linspace(1.26, 1.84, nd)
        for c in centres:
            g = 0.62 * np.exp(-0.5 * ((xs - c) / 0.058) ** 2)
            ax.fill_between(xs, y - 0.33, y - 0.33 + g, color="tab:blue",
                            alpha=0.22, lw=0)
            ax.plot([c, c], [y + 0.52, y + 0.16], color="0.35", lw=0.8)
            ax.plot(c, y + 0.6, "o", ms=4.5, color="0.2")
            ax.annotate("", xy=(c, y - 0.26), xytext=(c, y + 0.12),
                        arrowprops=dict(arrowstyle="-|>", color="0.35", lw=0.8))
        ax.text(1.995, y + 0.03, "= 1", fontsize=8.5, va="center",
                color="tab:blue", weight="bold")
    ax.text(1.55, 1.15, r"$N$ droplets $\rightarrow$ one surface,"
                        "\none kernel each, no forks",
            fontsize=8, ha="center", color="tab:blue")

    ax.set_xlim(-0.06, 2.08); ax.set_ylim(0.3, 9.9)
    ax.axvline(1.05, color="0.75", lw=0.8, ls="--")
    ax.axis("off")


def _panel_energy(ax, d):
    """E(t) for both modes.  This is the figure: ghost does not drift, it
    climbs one step per impact, which is what 'injects energy' looks like."""
    ax.set_title("(b)  total energy, inviscid and unshaken", fontsize=10,
                 loc="left")
    for mode in MODES:
        E = get(d, mode, "quiescent", 3.0, "E")
        con = get(d, mode, "quiescent", 3.0, "con").astype(bool)
        dt = float(get(d, mode, "quiescent", 3.0, "dt"))
        ke = float(get(d, mode, "quiescent", 3.0, "ke"))
        t = np.arange(E.size) * dt * 1e3
        ax.plot(t, (E - E[0]) / ke, color=COL[mode], lw=1.4, label=mode)
        if mode == "ghost":                 # mark the impacts doing the pumping
            onsets = np.where(con[1:] & ~con[:-1])[0] + 1
            ax.plot(t[onsets], (E[onsets] - E[0]) / ke, "o", ms=3.2,
                    color=COL[mode], mfc="white", mew=1.0, zorder=5)
    ax.axhline(0.0, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("time [ms]")
    ax.set_ylabel(r"$(E - E_0)\;/\;KE_{\rm impact}$")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    ax.text(0.985, 0.06,
            "energy is exactly conserved here,\nso every step is spurious",
            transform=ax.transAxes, fontsize=7.8, color="0.4",
            ha="right", va="bottom")


def fig_mechanism(d, stem):
    fig, ax = plt.subplots(1, 2, figsize=(12.6, 5.0),
                           gridspec_kw=dict(width_ratios=[1.0, 1.08]))
    _panel_bookkeeping(ax[0])
    _panel_energy(ax[1], d)
    fig.suptitle("The ghost surface: why it was tempting, and why it fails",
                 fontsize=11.5)
    fig.tight_layout()
    return _write(fig, stem)


# ----------------------------------------------- fig 2: the measurement -----

def _panel_drifts(ax, d):
    vxs = [1.0, 3.0, 8.0]
    for mode in MODES:
        ax.semilogy(vxs, [max(abs(float(get(d, mode, "quiescent", v, "dE_n"))),
                              FLOOR) for v in vxs],
                    "o-", color=COL[mode], label=f"{mode}  $|\\Delta E|$")
        ax.semilogy(vxs, [max(abs(float(get(d, mode, "quiescent", v, "dP_n"))),
                              FLOOR) for v in vxs],
                    "s--", color=COL[mode], alpha=0.55, mfc="none")
        ax.semilogy([0.35],
                    [max(abs(float(get(d, mode, "asym wave", 0.0, "dP_n"))),
                         FLOOR)],
                    "D", mfc="none", mew=1.2, color=COL[mode])
    ax.axhspan(FLOOR, 1e-13, color="0.9", zorder=0)
    ax.text(0.03, 0.035, "machine precision", transform=ax.transAxes,
            fontsize=7.5, color="0.45")
    ax.set_xlabel("initial $v_x$ [cm/s]")
    ax.set_ylabel(r"drift  (solid $|\Delta E|/KE_{\rm impact}$,"
                  "\n"
                  r"dashed $|\Delta P|/P_0$)")
    ax.set_title("(a)  both conservation laws, real vs ghost\n"
                 "diamonds at left: asymmetric wave, $v_x=0$", fontsize=10,
                 loc="left")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="center right")


def _panel_limit(ax, d):
    ma = d["t3_ma_over_m"]
    # energy only, for both modes: real's momentum drift sits at machine
    # precision and would stretch the axis over ten useless decades.  Ghost's
    # momentum is kept, because the claim is that BOTH laws converge.
    for mode in MODES:
        ax.loglog(ma, np.maximum(np.abs(d[f"t3_{mode}_dE"]), FLOOR), "o-",
                  color=COL[mode], label=f"{mode}  $|\\Delta E|$")
    ax.loglog(ma, np.maximum(np.abs(d["t3_ghost_dP"]), FLOOR), "s--",
              color=COL["ghost"], alpha=0.55, mfc="none",
              label=r"ghost  $|\Delta P|$")
    ax.axvline(MA_OVER_M, color="k", ls=":", lw=1.2)
    ax.text(MA_OVER_M * 1.14, 3.0e-5, f"our $m_a/m = {MA_OVER_M:.1f}$",
            rotation=90, fontsize=8.5, va="bottom", color="0.15")
    ax.set_xlabel(r"$m_a/m$   (set by the kernel width $s$)")
    ax.set_ylabel("drift  (normalised as in panel a)")
    ax.set_title(r"(b)  ghost is the $m_a/m\to\infty$ limit of real"
                 "\nit is an approximation, and we are not in it",
                 fontsize=10, loc="left")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper right")


def fig_measurement(d, stem):
    fig, ax = plt.subplots(1, 2, figsize=(12.6, 5.0))
    _panel_drifts(ax[0], d)
    _panel_limit(ax[1], d)
    fig.suptitle("Flat pool, inviscid, unshaken — the regime where both "
                 "conservation laws hold exactly", fontsize=11.5)
    fig.tight_layout()
    return _write(fig, stem)


def _write(fig, stem):
    png = os.path.join(_HERE, stem + ".png")
    pdf = os.path.join(_HERE, stem + ".pdf")
    fig.savefig(png, dpi=170)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"  wrote {png}\n  wrote {pdf}")
    return png


if __name__ == "__main__":
    d = load()
    fig_mechanism(d, "fig_ghost_mechanism")
    fig_measurement(d, "fig_ghost_measurement")
