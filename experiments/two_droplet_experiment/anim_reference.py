"""Animation of the reference run (run A: 0.94 Gamma_F, zeta = 0.2, C = 0.10), 60 s.

Left top:    the pool to scale, surface exaggerated, both droplets on it.
Left bottom: waterfall of the surface, one line per Faraday period, droplet paths in bold.
Right top:   horizontal phase space (x - x_c, v_x averaged over each T_F), last 5 s, last 0.5 s bold.
Right bottom: vertical phase space (z, v_z) of each droplet in the lab frame: the loops of the last 1 s
              faint, the latest bounce bold, the dot is the droplet now.

One frame per Faraday period at 40 fps, so the video plays in real time.
Reads data/ref_A_T60.npz (from run_cases.py); the solver is not run here.
  python anim_reference.py            -> out/anim/reference_run.mp4 (+ _final.png)
  python anim_reference.py --test     -> first 10 s only, for a quick look
  python anim_reference.py --snap 10,30  -> still frames at those times, no video
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.collections import LineCollection

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "anim"); os.makedirs(OUT, exist_ok=True)

F, G0, GAMMA_F, R = 80.0, 981.0, 5.419864594936371, 0.035
GAMMA = 0.94 * GAMMA_F
OM = 2 * np.pi * F
A = GAMMA * G0 / OM ** 2                 # container displacement amplitude (cm)
TF = 2.0 / F
COLS = ("#009E73", "#1A1A1A")            # left green, right black (as Figures 3-4)
NAMES = ("left droplet", "right droplet")
SURF = "#3A5FCD"
XC = (-1.4375, 1.4375)


sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "common"))
from geometry import rect_bottom, X as XS                     # the solver's own pool and grid


def main(test=False, snaps=None):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "font.size": 12, "axes.labelsize": 13, "axes.linewidth": 0.8})
    d = np.load(os.path.join(HERE, "data", "ref_A_T60.npz"))
    eta, ts, fx = d["eta"], d["ts"], d["fx"]
    tt, xx, yy, vy = d["tt"], d["xx"], d["yy"], d["vy"]
    X = XS; assert len(X) == eta.shape[1]
    zb, vb = -A * np.sin(OM * tt), -A * OM * np.cos(OM * tt)
    zl = yy - R + zb[:, None]                 # droplet bottom, lab frame (cm)
    vl = vy + vb[:, None]                     # vertical velocity, lab frame (cm/s)
    # droplet x once per T_F for the waterfall paths
    sx = np.stack([np.interp(ts, tt, xx[:, k]) for k in range(2)], 1)

    tF = ts / TF; dT = tF[1] - tF[0]
    amp = np.nanmax(np.abs(eta[len(eta) // 5:]))
    n = int(10 / TF) if test else len(ts)

    fig = plt.figure(figsize=(16, 9), dpi=120)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.9, 1.0], wspace=0.17, top=0.92, bottom=0.08, left=0.06, right=0.985)
    gl = outer[0].subgridspec(2, 1, height_ratios=[1.0, 2.6], hspace=0.10)
    gr = outer[1].subgridspec(2, 1, hspace=0.32, height_ratios=[1.0, 1.05])
    gv = gr[1].subgridspec(1, 2, wspace=0.08)
    aT = fig.add_subplot(gl[0]); aW = fig.add_subplot(gl[1], sharex=aT)
    aH = fig.add_subplot(gr[0])
    aPs = [fig.add_subplot(gv[0])]; aPs.append(fig.add_subplot(gv[1], sharex=aPs[0], sharey=aPs[0]))

    # pool
    ex = 0.25 / amp
    xf = np.linspace(-4, 4, 4001); hb = rect_bottom(xf)
    aT.fill_between(xf, -hb, -3.2, color="#D9D4CB", lw=0)
    aT.plot(xf, -hb, color="#4A453D", lw=1.0)
    surf, = aT.plot(X, ex * eta[0], color=SURF, lw=1.3)
    tdot = [aT.plot([], [], "o", color=c, ms=9, mec="white", mew=1.0, zorder=5)[0] for c in COLS]
    aT.set_ylim(-3.2, 0.5); aT.set_ylabel(r"$z$ (cm)")
    aT.text(0.995, 0.06, f"surface height ×{ex:.0f}", transform=aT.transAxes, ha="right", fontsize=11, color="0.35")
    aT.tick_params(labelbottom=False)

    # waterfall
    WIN = 200.0
    xm = (X > -2.6) & (X < 2.6)
    sc = 6.0 * dT / amp
    segs = [np.column_stack([X[xm], tF[i] + sc * eta[i][xm]]) for i in range(len(ts))]
    lc = LineCollection([], colors=SURF, linewidths=0.4, alpha=0.75); aW.add_collection(lc)
    for ax in (aT, aW):
        for w in (-2.1, -0.9, 0.9, 2.1):
            ax.axvline(w, color="0.55", ls=":", lw=0.9)
    paths = [aW.plot([], [], color=c, lw=2.8)[0] for c in COLS]
    heads = [aW.plot([], [], "o", color=c, ms=8, mec="white", mew=1.0)[0] for c in COLS]
    aW.set_xlim(-2.6, 2.6); aW.set_xticks([-2.1, -1.4375, -0.9, 0, 0.9, 1.4375, 2.1])
    aW.set_xticklabels(["−2.1", "", "−0.9", "0", "0.9", "", "2.1"])
    aW.set_xlabel(r"$x$ (cm)"); aW.set_ylabel(r"time (Faraday periods $T_F$)")
    aW.text(-1.4375, -0.06, "cavity", transform=aW.get_xaxis_transform(), ha="center", va="top", fontsize=11, color="0.35")
    aW.text(1.4375, -0.06, "cavity", transform=aW.get_xaxis_transform(), ha="center", va="top", fontsize=11, color="0.35")
    nwin = int(round(WIN / dT))

    # vertical phase space, lab frame
    sk = tt > 2.0
    VWIN = 1.0                                          # seconds of loops shown in the vertical panels
    for k, ax in enumerate(aPs):
        ax.axhline(0, color="0.85", lw=0.7); ax.axvline(0, color="0.85", lw=0.7)
        ax.set_xlabel(r"$z - R$ (mm)")
    aPs[0].set_xlim(np.min(zl[sk]) * 10 - 0.15, np.max(zl[sk]) * 10 + 0.15)
    vmax = np.max(np.abs(vl[sk])) * 1.08
    aPs[0].set_ylim(-vmax, vmax)
    aPs[0].set_ylabel(r"$v_z$ (cm/s)")
    aPs[1].tick_params(labelleft=False)
    vlc = [LineCollection([], colors=c, linewidths=0.8, alpha=0.2) for c in COLS]     # last 1 s, faint
    for k in range(2): aPs[k].add_collection(vlc[k])
    vhd = [aPs[k].plot([], [], color=COLS[k], lw=2.2)[0] for k in range(2)]          # latest bounce
    vdot = [aPs[k].plot([], [], "o", color=COLS[k], ms=8, mec="white", mew=1.0, zorder=5)[0] for k in range(2)]
    nst = int(round(np.mean(np.diff(tt)) ** -1 * TF))      # samples per T_F

    # horizontal phase space: x - x_c against v_x averaged over each T_F
    sv = np.gradient(sx, TF, axis=0)
    hx = sx - np.array(XC)[None, :]
    hk = ts > 2.0
    aH.set_xlim(np.min(hx[hk]) * 10 - 0.3, np.max(hx[hk]) * 10 + 0.3)
    hv = np.max(np.abs(sv[hk])) * 1.1
    aH.set_ylim(-hv, hv)
    aH.axhline(0, color="0.85", lw=0.7); aH.axvline(0, color="0.85", lw=0.7)
    aH.set_xlabel(r"distance from cavity centre $x - x_c$ (mm)")
    aH.set_ylabel(r"$v_x$ (cm/s)")
    hold = [aH.plot([], [], color=c, lw=0.8, alpha=0.3)[0] for c in COLS]
    hhd = [aH.plot([], [], color=c, lw=2.2)[0] for c in COLS]
    hdot = [aH.plot([], [], "o", color=c, ms=8, mec="white", mew=1.0)[0] for c in COLS]
    nht, nhh = int(round(5.0 / TF)), int(round(0.5 / TF))

    # key and clock above the figure
    for k in range(2):
        aT.plot([], [], "o-", color=COLS[k], lw=2.5, ms=8, label=NAMES[k])
    fig.legend(*aT.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.055, 0.995),
               frameon=False, fontsize=13, ncol=2)
    tlab = fig.text(0.985, 0.965, "", ha="right", va="center", fontsize=15)

    def update(i):
        t = ts[i]
        surf.set_ydata(ex * eta[i])
        lc.set_segments(segs[max(0, i - nwin):i + 1])
        top = max(WIN, t / TF)
        aW.set_ylim(top - WIN, top + 8 * dT)
        j = int(np.searchsorted(tt, t))
        for k in range(2):
            tdot[k].set_data([fx[i, k]], [ex * np.interp(fx[i, k], X, eta[i])])
            paths[k].set_data(sx[:i + 1, k], tF[:i + 1])
            heads[k].set_data([fx[i, k]], [tF[i]])
            j0 = max(0, j - int(VWIN / TF) * nst)
            vlc[k].set_segments([np.column_stack([zl[q:q + nst + 1, k] * 10, vl[q:q + nst + 1, k]])
                                 for q in range(j0, j, nst)])
            jh = max(0, j - nst)
            vhd[k].set_data(zl[jh:j + 1, k] * 10, vl[jh:j + 1, k])
            if j > 0:
                vdot[k].set_data([zl[j, k] * 10], [vl[j, k]])
            a = np.arange(max(0, i - nht), i + 1); a = a[hk[a]]
            b = np.arange(max(0, i - nhh), i + 1); b = b[hk[b]]
            hold[k].set_data(hx[a, k] * 10, sv[a, k]); hhd[k].set_data(hx[b, k] * 10, sv[b, k])
            if hk[i]:
                hdot[k].set_data([hx[i, k] * 10], [sv[i, k]])
        tlab.set_text(f"t = {t:5.2f} s   (real time)")
        return []

    if snaps:                                            # still frames only, no video
        for ts_ in snaps:
            update(int(np.argmin(np.abs(ts - ts_))))
            fn = os.path.join(OUT, f"snap_t{ts_:g}.png"); fig.savefig(fn, dpi=120); print("saved", fn)
        return
    name = "reference_run_test" if test else "reference_run"
    out = os.path.join(OUT, name + ".mp4")
    ani = animation.FuncAnimation(fig, update, frames=n, blit=False)
    ani.save(out, writer=animation.FFMpegWriter(fps=40, bitrate=4000, extra_args=["-pix_fmt", "yuv420p"]))
    update(n - 1); fig.savefig(out.replace(".mp4", "_final.png"), dpi=120)
    print("saved", out)


if __name__ == "__main__":
    snaps = [float(v) for v in sys.argv[sys.argv.index("--snap") + 1].split(",")] if "--snap" in sys.argv else None
    main(test="--test" in sys.argv, snaps=snaps)
