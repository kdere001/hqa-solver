"""
The case for the linear spring WITHOUT Bush.

`fig_modes` compares our bouncing modes against Bush's regime diagram, and that
comparison has a weakness worth taking seriously: Bush's experiment is 3D and
this model is 2D.  In 2D radiated waves do not spread as 1/sqrt(r), so radiation
damping is systematically too strong and there is no reason the mode boundaries
should land in the same places.  Agreement there is encouraging; disagreement
is not evidence against the force law.  Either way it is the wrong instrument
for choosing between contact laws.

So this figure makes the same argument using no experimental input at all.
Three tests, each internal to the model:

  (a) SCALING against the full solver.  The kinematic-match solver -- the same
      2D physics at higher fidelity -- gives t_c ~ v^(+0.152) and
      delta_max ~ v^(+1.000) across a 7x impact-speed range.  Frozen-fluid
      theory for F ~ delta^n predicts t_c ~ v^((1-n)/(1+n)) and
      delta_max ~ v^(2/(1+n)), so each candidate law makes a falsifiable
      prediction.  This is a reduced model being checked against a better model
      of the same physics, which is exactly what it is for.

  (b) RETENTION.  Does the law keep the droplet across the gamma sweep?  Losing
      it is a failure in the model's own terms -- the droplet leaves the domain
      where the model means anything -- with no appeal to experiment.

  (c) CHATTER.  Impacts per drive period.  The capped law's plateau makes the
      force jump 0 -> F_max discontinuously at contact onset, an impulsive
      contact, which shows up as a numerical pathology rather than a physical
      mode.

Panel (a) is analytic.  Panels (b) and (c) read the .npz written by force_law.py.

Run:  python experiments/force_law_experiment/force_law.py --law all   # writes the npz
      python experiments/force_law_experiment/plot_internal_comparison.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# measured by the full (kinematic-match) solver over a 7x impact-speed range;
# recorded in PLAN.md, which fixed them BEFORE this comparison was made
MEAS_TC, MEAS_DMAX = 0.152, 1.000

LAWS = [("linear",      "linear  $F\\propto\\delta$",        "tab:blue"),
        ("capped_n0.5", "capped  $n=0.5$",                   "tab:orange"),
        ("capped_n1.5", "capped  $n=1.5$",                   "tab:red")]


def tc_exp(n):
    """Frozen-fluid contact-time exponent for F ~ delta^n."""
    return (1.0 - n) / (1.0 + n)


def dmax_exp(n):
    """Frozen-fluid max-deflection exponent for F ~ delta^n."""
    return 2.0 / (1.0 + n)


def _load(tag):
    return np.load(os.path.join(_HERE, f"sweep_{tag}.npz"), allow_pickle=False)


# --------------------------------------------------------------- panel (a)
def _panel_scaling(ax):
    """Each candidate's predicted exponent against what the full solver did.

    The distance from the dashed line IS the error, so the panel can be read
    without doing any arithmetic.
    """
    cands = [("linear, $F\\propto\\delta^{+1}$",            1.0,  "tab:blue"),
             ("capped plateau, $F=F_{max}$",                0.0,  "0.45"),
             ("capped tail, $F\\propto\\delta^{-0.3}$",    -0.3,  "tab:orange"),
             ("capped tail, $F\\propto\\delta^{-0.5}$",    -0.5,  "tab:red")]

    rows = [("contact time\n$t_c \\sim v^{\\,p}$",      tc_exp,   MEAS_TC),
            ("max deflection\n$\\delta_{max} \\sim v^{\\,p}$", dmax_exp, MEAS_DMAX)]

    for ri, (rlab, fn, meas) in enumerate(rows):
        y = 1 - ri
        ax.axhline(y, color="0.9", lw=8, zorder=0)
        # what the full solver actually measured
        ax.plot([meas], [y], marker="|", ms=26, mew=2.6, color="k", zorder=5)
        ax.annotate("full solver\nmeasured" if ri == 0 else "",
                    xy=(meas, y + 0.22), ha="center", va="bottom",
                    fontsize=8, color="k", linespacing=1.15)
        for lab, n, col in cands:
            p = fn(n)
            ax.plot([p], [y], "o", ms=9, color=col, zorder=4,
                    mec="white", mew=1.0)
            # the error bar from the measurement to the prediction
            ax.plot([meas, p], [y, y], color=col, lw=1.4, alpha=0.55, zorder=3)

    ax.set_yticks([1, 0])
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_ylim(-1.35, 1.72)
    ax.set_xlim(-0.35, 4.5)
    ax.set_xlabel("exponent $p$")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=c,
                          mec="white", label=l) for l, _, c in cands]
    handles.insert(0, plt.Line2D([], [], marker="|", ls="", ms=13, mew=2.4,
                                 color="k", label="full solver (measured)"))
    ax.legend(handles=handles, fontsize=7.8, loc="lower center",
              framealpha=0.95, borderpad=0.5, ncol=1)
    ax.set_title("(a)  each law's predicted scaling vs. the full solver's\n"
                 "linear lands on $\\delta_{max}$ exactly; the decaying tail is "
                 "off by $3.0$", fontsize=9.5, loc="left")


# --------------------------------------------------------------- panel (b)
def _panel_retention(ax):
    """Fraction of the gamma sweep in which the droplet is still there."""
    fracs, labels, cols = [], [], []
    for tag, lab, col in LAWS:
        d = _load(tag)
        kept = ~d["punched"].astype(bool)
        fracs.append(100.0 * kept.mean())
        labels.append(f"{lab}\n{kept.sum()}/{len(kept)}")
        cols.append(col)

    ypos = np.arange(len(fracs))[::-1]
    ax.barh(ypos, fracs, height=0.55, color=cols, alpha=0.9)
    for y, f in zip(ypos, fracs):
        ax.text(f + 2.5, y, f"{f:.0f}%", va="center", fontsize=9.5)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("shaking amplitudes where the droplet survives  [%]")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_title("(b)  does the law keep the droplet at all?\n"
                 "a loss is a failure in the model's own terms",
                 fontsize=9.5, loc="left")


# --------------------------------------------------------------- panel (c)
def _panel_chatter(ax):
    """Impacts per drive period.  Above 1 the contact is ringing, not bouncing."""
    for li, (tag, lab, col) in enumerate(LAWS):
        d = _load(tag)
        g, r, pu = d["gamma"], d["ratio"], d["punched"].astype(bool)
        ok = np.isfinite(r) & ~pu
        if ok.sum():
            ax.plot(g[ok], r[ok], "o-", ms=4, lw=1.3, color=col, label=lab)
        else:
            # lost everywhere: no line to draw, but it must still be named
            ax.plot([], [], "x", ms=6, color=col, label=lab + "  (lost at every $\\gamma$)")
        if pu.any():
            # mark where the droplet was lost, so the gaps are not mysterious
            ax.plot(g[pu], np.full(pu.sum(), 0.37 + 0.055 * li), "x",
                    ms=5, color=col, alpha=0.9)

    ax.axhline(1.0, color="0.4", ls=":", lw=1.2)
    ax.text(ax.get_xlim()[1], 1.06, "one impact per drive period ",
            ha="right", va="bottom", fontsize=8, color="0.35")
    ax.text(0.30, 0.44, "×  = droplet lost", fontsize=8, color="0.35",
            va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.30, 46)
    ax.set_xlabel("shaking amplitude  $\\gamma/g$")
    ax.set_ylabel("impacts per drive period")
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.95)
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_title("(c)  the plateau's discontinuous onset rings\n"
                 "linear never exceeds one impact per period",
                 fontsize=9.5, loc="left")


def fig_internal(stem="fig_internal_comparison"):
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))
    _panel_scaling(axes[0])
    _panel_retention(axes[1])
    _panel_chatter(axes[2])
    fig.suptitle("Choosing the contact law without any experimental input",
                 fontsize=12.5, y=1.02)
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
    fig_internal()
