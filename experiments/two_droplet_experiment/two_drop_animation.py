"""
Two freely bouncing drops, one in each side cavity of the mapped pool, with the
horizontal (x, v_x) and vertical (y, v_y) phase-space trajectories of both drawn
as the simulation plays.  Same free model as cavity_walker.py (load F/W_eq,
t_c = 4.9 ms, dashpot zeta, contact drag C), now with two drops.

The drops are started asymmetrically (different x offsets and release heights),
so their vertical phases are independent from the start.

Usage:
    python experiments/two_droplet_experiment/two_drop_animation.py --frac 0.94 --zeta 0.2 --C 0.05 --T 30
Output: experiments/trapped_walker_experiment/cavity_walker/two_<case>.mp4 (+ .npz recording)
"""
import argparse
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                       # noqa: E402
import matplotlib                                                         # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                           # noqa: E402
from matplotlib import animation                                          # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           os.path.join(_ROOT, "experiments", "trapped_walker_experiment"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cavity_walker as cw                                                # noqa: E402
import damped_bounce as db                                                # noqa: E402
from geometry import rect_bottom, X                                       # noqa: E402

TF = 2.0 / db.F_DRIVE
XC = (-1.4375, 1.4375)                  # cavity centres (deepest points)
WALLS = ((-2.1, -0.9), (0.9, 2.1))
COL = ("C0", "C3")


def record(frac, zeta, C, T, t_c, starts, heights, strobe=2, every=4):
    wave, drops = cw.build(frac * db.GAMMA_F, zeta, t_c, starts[0], h0=heights[0], C=C)
    rho_eff = drops.drops[0].density if hasattr(drops.drops[0], "density") else None
    d0 = drops.drops[0]
    drops.add_drop(starts[1], cw.R + heights[1], 0.0, 0.0, radius=cw.R,
                   density=db.FL["rho_d"] * 4.0 * cw.R / (3.0 * cw.W_EQ))
    drops.update_forces(wave)
    D = drops.drops
    n = int(round(T / db.DT))
    fevery = int(round(strobe * TF / db.DT))
    etas, ts, fx = [], [], []
    tt, xx, vx, yy, vy, ee = [], [], [], [], [], []
    for i in range(n):
        g = wave.g_of_t()
        wave.kick(db.DT / 2, drops.pressure)
        drops.kick(db.DT / 2, g)
        wave.drift(db.DT)
        drops.drift(db.DT)
        drops.update_forces(wave)
        g1 = wave.g_of_t()
        wave.kick(db.DT / 2, drops.pressure)
        drops.kick(db.DT / 2, g1)
        if i % every == 0:
            tt.append(wave.t)
            xx.append([d.x for d in D]); vx.append([d.vx for d in D])
            yy.append([d.y for d in D]); vy.append([d.vy for d in D])
            ee.append([np.interp(d.x, X, wave.eta) for d in D])
        if i % fevery == 0:
            etas.append(wave.eta.copy()); ts.append(wave.t); fx.append([d.x for d in D])
        if not np.isfinite(wave.eta).all():
            print("blew up", wave.t, flush=True)
            break
        if i % int(5.0 / db.DT) == 0:
            print(f"t = {wave.t:5.1f}  x = {[round(d.x, 4) for d in D]}", flush=True)
    return dict(eta=np.array(etas), ts=np.array(ts), fx=np.array(fx), tt=np.array(tt),
                xx=np.array(xx), vx=np.array(vx), yy=np.array(yy), vy=np.array(vy),
                ee=np.array(ee))


def derived(rec):
    """Quantities for the informative panels.
    impacts: start of each contact (clearance y - R - eta <= 0), per drop
    phase:   drive phase of each impact over one Faraday period, in [0, 4 pi)
             (0..2pi and 2pi..4pi are the two drive cycles of a T_F: parity)
    strobe:  x once per T_F, and v_x = dx/T_F (contact spikes averaged out)"""
    tt, xx, yy, ee = rec["tt"], rec["xx"], rec["yy"], rec["ee"]
    om = 2 * np.pi * db.F_DRIVE
    imp_t, imp_ph = [], []
    for k in range(2):
        c = yy[:, k] - cw.R - ee[:, k]
        on = np.where((c[:-1] > 0) & (c[1:] <= 0))[0] + 1
        imp_t.append(tt[on])
        imp_ph.append((om * tt[on]) % (4 * np.pi))
    ts = np.arange(0.0, tt[-1], TF)
    xs = np.stack([np.interp(ts, tt, xx[:, k]) for k in range(2)], 1)
    vs = np.gradient(xs, TF, axis=0)
    return imp_t, imp_ph, ts, xs, vs


COLS = ("C3", "k")                          # left red, right black (Nachbin's colours)
NAMES = ("left", "right")


def style():
    """LaTeX typesetting for every label (Computer Modern)."""
    plt.rcParams.update({"text.usetex": True, "font.family": "serif",
                         "font.serif": ["Computer Modern Roman"], "font.size": 11,
                         "axes.titlesize": 11, "axes.labelsize": 12,
                         "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10})


def record_window(frac, zeta, C, t_c, starts, heights, t0, t1, eta_every=50, every=5):
    """Re-run the same simulation (same loop, deterministic) and record finely
    in [t0, t1]: eta every `eta_every` steps, drops every `every` steps."""
    wave, drops = cw.build(frac * db.GAMMA_F, zeta, t_c, starts[0], h0=heights[0], C=C)
    drops.add_drop(starts[1], cw.R + heights[1], 0.0, 0.0, radius=cw.R,
                   density=db.FL["rho_d"] * 4.0 * cw.R / (3.0 * cw.W_EQ))
    drops.update_forces(wave)
    D = drops.drops
    n1 = int(round(t1 / db.DT))
    n0 = int(round(t0 / db.DT))
    out = {k: [] for k in ("te", "eta", "fx", "fy", "tt", "xx", "yy", "vy", "ee")}
    for i in range(n1):
        g = wave.g_of_t()
        wave.kick(db.DT / 2, drops.pressure)
        drops.kick(db.DT / 2, g)
        wave.drift(db.DT)
        drops.drift(db.DT)
        drops.update_forces(wave)
        g1 = wave.g_of_t()
        wave.kick(db.DT / 2, drops.pressure)
        drops.kick(db.DT / 2, g1)
        if i >= n0:
            if i % every == 0:
                out["tt"].append(wave.t)
                out["xx"].append([d.x for d in D]); out["yy"].append([d.y for d in D])
                out["vy"].append([d.vy for d in D])
                out["ee"].append([np.interp(d.x, X, wave.eta) for d in D])
            if i % eta_every == 0:
                out["te"].append(wave.t); out["eta"].append(wave.eta.copy())
                out["fx"].append([d.x for d in D]); out["fy"].append([d.y for d in D])
        if i % int(5.0 / db.DT) == 0:
            print(f"t = {wave.t:5.1f}  x = {[round(d.x, 4) for d in D]}", flush=True)
    return {k: np.array(v) for k, v in out.items()}


def _save(fig, update, n, out, fps):
    ani = animation.FuncAnimation(fig, update, frames=n, blit=False)
    ani.save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=3500), dpi=100)
    update(n - 1)
    fig.savefig(out.replace(".mp4", "_final.png"), dpi=130)
    plt.close(fig)


def render_overview(rec, out, fps=30, WIN=200.0, htrail=5.0, hhead=0.5):
    """Top: the pool (true bottom, surface exaggerated, drops on it).
    Bottom left: Nachbin-style waterfall, drop paths bold.  Bottom right:
    horizontal phase space (x - x_c, v_x averaged over each T_F)."""
    from matplotlib.collections import LineCollection
    style()
    eta, ts, fx = rec["eta"], rec["ts"], rec["fx"]
    _, _, st, sx, sv = derived(rec)
    hb = rect_bottom(X)
    tF = ts / TF
    dT = tF[1] - tF[0]
    amp = np.nanmax(np.abs(eta[len(eta) // 5:])) or 1e-3

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 3.2], width_ratios=[2.0, 1.0],
                          hspace=0.08, wspace=0.2, top=0.97, bottom=0.07, left=0.06, right=0.98)
    aT = fig.add_subplot(gs[0, 0])
    aW = fig.add_subplot(gs[1, 0], sharex=aT)
    aH = fig.add_subplot(gs[1, 1])
    aK = fig.add_subplot(gs[0, 1]); aK.axis("off")

    ex = 0.25 / amp
    aT.fill_between(X, -hb, -3.2, color="0.82", lw=0)
    aT.plot(X, -hb, "k", lw=1.0)
    surf, = aT.plot(X, ex * eta[0], color="#3a3ad0", lw=1.2)
    tdots = [aT.plot([], [], "o", color=c, ms=8, zorder=5)[0] for c in COLS]
    aT.set_ylim(-3.2, 0.5); aT.set_ylabel(r"$z$ (cm)")
    aT.text(0.99, 0.07, rf"surface $\times{ex:.0f}$", transform=aT.transAxes, ha="right",
            fontsize=10, color="0.3")
    aT.tick_params(labelbottom=False)

    xm = (X > -2.6) & (X < 2.6)
    sc = 6.0 * dT / amp
    segs = [np.column_stack([X[xm], tF[i] + sc * eta[i][xm]]) for i in range(len(ts))]
    lc = LineCollection([], colors="#3a3ad0", linewidths=0.35, alpha=0.8)
    aW.add_collection(lc)
    for ax in (aT, aW):
        for w in (-2.1, -0.9, 0.9, 2.1):
            ax.axvline(w, color="#3a3ad0", ls=":", lw=1.0)
    paths = [aW.plot([], [], color=c, lw=2.6)[0] for c in COLS]
    heads = [aW.plot([], [], "o", color=c, ms=7)[0] for c in COLS]
    aW.set_xlim(-2.6, 2.6)
    aW.set_xticks([-2.1, -0.9, -0.5, 0.5, 0.9, 2.1])
    aW.set_xlabel(r"$x$ (cm)"); aW.set_ylabel(r"$t/T_F$")
    nwin = int(round(WIN / dT))

    hx = np.stack([sx[:, 0] - XC[0], sx[:, 1] - XC[1]], 1)
    sk = st > 2.0
    htr = [aH.plot([], [], color=c, lw=0.8, alpha=0.35)[0] for c in COLS]
    hhd = [aH.plot([], [], color=c, lw=2.2)[0] for c in COLS]
    hdot = [aH.plot([], [], "o", color=c, ms=7)[0] for c in COLS]
    aH.set_xlim(np.nanmin(hx[sk]) - 0.03, np.nanmax(hx[sk]) + 0.03)
    aH.set_ylim(np.nanmin(sv[sk]) * 1.15, np.nanmax(sv[sk]) * 1.15)
    aH.axvline(0, color="0.85", lw=0.6); aH.axhline(0, color="0.85", lw=0.6)
    aH.set_xlabel(r"$x - x_c$ (cm)")
    aH.set_ylabel(r"$\langle v_x \rangle_{T_F}$ (cm/s)")
    aH.set_title(rf"horizontal phase space (last {htrail:g} s)")
    for k in range(2):
        aK.plot([], [], "o-", color=COLS[k], label=rf"{NAMES[k]} drop")
    aK.legend(loc="center", frameon=False, fontsize=12)
    tlab = aK.text(0.5, 0.15, "", transform=aK.transAxes, ha="center", fontsize=13)
    nht, nhh = int(htrail / TF), max(1, int(hhead / TF))

    def update(i):
        t = ts[i]
        surf.set_ydata(ex * eta[i])
        lc.set_segments(segs[max(0, i - nwin):i + 1])
        top = max(WIN, t / TF)
        aW.set_ylim(top - WIN, top + 8 * dT)
        js = int(np.searchsorted(st, t))
        m = st <= t
        for k in range(2):
            tdots[k].set_data([fx[i, k]], [ex * np.interp(fx[i, k], X, eta[i])])
            paths[k].set_data(sx[m, k], st[m] / TF)
            heads[k].set_data([fx[i, k]], [t / TF])
            aa = np.arange(max(0, js - nht), js); aa = aa[sk[aa]] if aa.size else aa
            htr[k].set_data(hx[aa, k], sv[aa, k])
            bb = np.arange(max(0, js - nhh), js)
            hhd[k].set_data(hx[bb, k], sv[bb, k])
            if js > 0:
                hdot[k].set_data([hx[js - 1, k]], [sv[js - 1, k]])
        tlab.set_text(rf"$t = {t:5.2f}$ s $= {t / TF:.0f}\,T_F$")
        return []

    _save(fig, update, len(ts), out, fps)


def sync_measures(rec, detrend_s=5.0, smooth_s=2.0):
    """Horizontal phase difference and locking strength on the T_F strobe, and
    the vertical offset of each left impact to the nearest right impact.
    dphi: analytic-signal phase of (x - running mean) of the left drop minus the
    right one (0 = moving together, 180 = mirror images); lock = |<e^{i dphi}>|
    over smooth_s.  The analytic signal uses the whole record (not causal)."""
    from scipy.signal import hilbert
    from scipy.ndimage import uniform_filter1d
    imp_t, imp_ph, st, sx, sv = derived(rec)
    nd, ns = int(detrend_s / TF), int(smooth_s / TF)
    ys = [sx[:, k] - uniform_filter1d(sx[:, k], nd, mode="nearest") for k in range(2)]
    z = np.exp(1j * np.angle(hilbert(ys[0]) * np.conj(hilbert(ys[1]))))
    zs = uniform_filter1d(z.real, ns) + 1j * uniform_filter1d(z.imag, ns)
    dphi = np.degrees(np.angle(zs)) % 360
    lock = np.abs(zs)
    TD = 1.0 / db.F_DRIVE
    iL, iR = imp_t
    j = np.searchsorted(iR, iL).clip(1, len(iR) - 1)
    near = np.where(np.abs(iR[j] - iL) < np.abs(iR[j - 1] - iL), iR[j], iR[j - 1])
    voff = ((iL - near) / TD + 1) % 2 - 1
    return st, sx, dphi, lock, iL, voff


def render_sync(rec, out, fps=30, WIN=200.0, ctrail=5.0, chead=0.5, t_skip=2.0):
    """Synchronisation overview.  Top: the pool.  Left: waterfall with drop paths.
    Right: configuration plane (x_L, x_R), horizontal phase difference with
    locking strength, and the vertical (impact-time) offset between the drops."""
    from matplotlib.collections import LineCollection
    style()
    eta, ts, fx = rec["eta"], rec["ts"], rec["fx"]
    st, sx, dphi, lock, iL, voff = sync_measures(rec)
    hb = rect_bottom(X)
    tF = ts / TF
    dT = tF[1] - tF[0]
    amp = np.nanmax(np.abs(eta[len(eta) // 5:])) or 1e-3
    T_end = ts[-1]

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 3.2], width_ratios=[1.75, 1.0],
                          hspace=0.08, wspace=0.16, top=0.97, bottom=0.07, left=0.05, right=0.94)
    aT = fig.add_subplot(gs[0, 0])
    aW = fig.add_subplot(gs[1, 0], sharex=aT)
    gr = gs[:, 1].subgridspec(3, 1, height_ratios=[1.35, 1.0, 1.0], hspace=0.45)
    aC = fig.add_subplot(gr[0]); aD = fig.add_subplot(gr[1]); aV = fig.add_subplot(gr[2], sharex=aD)

    # pool
    ex = 0.25 / amp
    aT.fill_between(X, -hb, -3.2, color="0.82", lw=0)
    aT.plot(X, -hb, "k", lw=1.0)
    surf, = aT.plot(X, ex * eta[0], color="#3a3ad0", lw=1.2)
    tdots = [aT.plot([], [], "o", color=c, ms=8, zorder=5)[0] for c in COLS]
    aT.set_ylim(-3.2, 0.5); aT.set_ylabel(r"$z$ (cm)")
    aT.text(0.99, 0.07, rf"surface $\times{ex:.0f}$", transform=aT.transAxes, ha="right",
            fontsize=10, color="0.3")
    tlab = aT.text(0.01, 0.07, "", transform=aT.transAxes, fontsize=11)
    aT.tick_params(labelbottom=False)

    # waterfall
    xm = (X > -2.6) & (X < 2.6)
    sc = 6.0 * dT / amp
    segs = [np.column_stack([X[xm], tF[i] + sc * eta[i][xm]]) for i in range(len(ts))]
    lc = LineCollection([], colors="#3a3ad0", linewidths=0.35, alpha=0.8)
    aW.add_collection(lc)
    for ax in (aT, aW):
        for w_ in (-2.1, -0.9, 0.9, 2.1):
            ax.axvline(w_, color="#3a3ad0", ls=":", lw=1.0)
    paths = [aW.plot([], [], color=c, lw=2.6)[0] for c in COLS]
    heads = [aW.plot([], [], "o", color=c, ms=7)[0] for c in COLS]
    aW.set_xlim(-2.6, 2.6)
    aW.set_xticks([-2.1, -0.9, -0.5, 0.5, 0.9, 2.1])
    aW.set_xlabel(r"$x$ (cm)"); aW.set_ylabel(r"$t/T_F$")
    nwin = int(round(WIN / dT))

    # configuration plane
    # positions about each drop's running mean (the same detrending as dphi), so
    # the drift of the mean position does not hide the relative oscillation
    from scipy.ndimage import uniform_filter1d
    nd5 = int(5.0 / TF)
    cx, cy = [sx[:, k] - uniform_filter1d(sx[:, k], nd5, mode="nearest") for k in range(2)]
    sk = st > t_skip
    lim = 1.1 * max(np.abs(cx[sk]).max(), np.abs(cy[sk]).max())
    aC.plot([-lim, lim], [-lim, lim], ":", color="C0", lw=1.2, label=r"in phase")
    aC.plot([-lim, lim], [lim, -lim], ":", color="C2", lw=1.2, label=r"mirror")
    ctr, = aC.plot([], [], color="0.55", lw=0.7)
    chd, = aC.plot([], [], color="k", lw=2.0)
    cdot, = aC.plot([], [], "o", color="k", ms=6)
    aC.set_xlim(-lim, lim); aC.set_ylim(-lim, lim); aC.set_aspect("equal")
    aC.set_xlabel(r"$x_L - \langle x_L\rangle_{5\,\mathrm{s}}$ (cm)")
    aC.set_ylabel(r"$x_R - \langle x_R\rangle_{5\,\mathrm{s}}$ (cm)")
    aC.set_title(rf"configuration plane (last {ctrail:g} s)")
    aC.legend(loc="lower right", frameon=False, fontsize=9)

    # horizontal phase difference + locking
    for v_ in (0, 180, 360):
        aD.axhline(v_, color="0.88", lw=2.0, zorder=0)
    dl, = aD.plot([], [], ".", ms=2.0, color="k")
    aD.set_ylim(0, 360); aD.set_yticks([0, 90, 180, 270, 360]); aD.set_xlim(t_skip, T_end)
    aD.set_ylabel(r"$\Delta\varphi_x$ (deg)")
    aD.set_title(r"horizontal phase difference ($180^\circ$ = mirror)")
    aL = aD.twinx()
    ll, = aL.plot([], [], color="C1", lw=1.2)
    aL.set_ylim(0, 1.05); aL.set_ylabel(r"locking", color="C1"); aL.tick_params(axis="y", colors="C1")
    aD.tick_params(labelbottom=False)

    # vertical offset
    for v_ in (-1, 0, 1):
        aV.axhline(v_, color="0.88", lw=2.0, zorder=0)
    vl, = aV.plot([], [], ".", ms=2.5, color="k")
    aV.set_ylim(-1.05, 1.05); aV.set_yticks([-1, -0.5, 0, 0.5, 1])
    aV.set_xlabel(r"$t$ (s)"); aV.set_ylabel(r"$\Delta t_{\mathrm{imp}}$ (drive per.)")
    aV.set_title(r"vertical offset: left impact $-$ nearest right impact")

    nct, nch = int(ctrail / TF), max(1, int(chead / TF))

    def update(i):
        t = ts[i]
        surf.set_ydata(ex * eta[i])
        lc.set_segments(segs[max(0, i - nwin):i + 1])
        top = max(WIN, t / TF)
        aW.set_ylim(top - WIN, top + 8 * dT)
        js = int(np.searchsorted(st, t))
        m = st <= t
        for k in range(2):
            tdots[k].set_data([fx[i, k]], [ex * np.interp(fx[i, k], X, eta[i])])
            paths[k].set_data(sx[m, k], st[m] / TF)
            heads[k].set_data([fx[i, k]], [t / TF])
        aa = np.arange(max(0, js - nct), js); aa = aa[sk[aa]] if aa.size else aa
        ctr.set_data(cx[aa], cy[aa])
        bb = np.arange(max(0, js - nch), js); bb = bb[sk[bb]] if bb.size else bb
        chd.set_data(cx[bb], cy[bb])
        if js > 0 and sk[js - 1]:
            cdot.set_data([cx[js - 1]], [cy[js - 1]])
        mm = m & sk
        dl.set_data(st[mm], dphi[mm])
        ll.set_data(st[mm], lock[mm])
        mv = iL <= t
        vl.set_data(iL[mv], voff[mv])
        tlab.set_text(rf"$t = {t:5.2f}$ s $= {t / TF:.0f}\,T_F$")
        return []

    _save(fig, update, len(ts), out, fps)


def render_horizontal(rec, out, fps=30, htrail=5.0, hhead=0.5, twin=10.0):
    """Horizontal dynamics only: the (x - x_c, <v_x>_TF) phase space of both
    drops (large), with x - x_c (t) and <v_x>_TF (t) over a scrolling window."""
    style()
    ts = rec["ts"]
    _, _, st, sx, sv = derived(rec)
    hx = np.stack([sx[:, 0] - XC[0], sx[:, 1] - XC[1]], 1)
    sk = st > 2.0

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], hspace=0.3, wspace=0.22,
                          top=0.95, bottom=0.09, left=0.07, right=0.98)
    aH = fig.add_subplot(gs[:, 0])
    aX = fig.add_subplot(gs[0, 1])
    aU = fig.add_subplot(gs[1, 1], sharex=aX)

    htr = [aH.plot([], [], color=c, lw=0.8, alpha=0.35)[0] for c in COLS]
    hhd = [aH.plot([], [], color=c, lw=2.4)[0] for c in COLS]
    hdot = [aH.plot([], [], "o", color=c, ms=8, label=rf"{NAMES[k]} drop")[0]
            for k, c in enumerate(COLS)]
    aH.set_xlim(np.nanmin(hx[sk]) - 0.03, np.nanmax(hx[sk]) + 0.03)
    aH.set_ylim(np.nanmin(sv[sk]) * 1.15, np.nanmax(sv[sk]) * 1.15)
    aH.axvline(0, color="0.85", lw=0.6); aH.axhline(0, color="0.85", lw=0.6)
    aH.set_xlabel(r"$x - x_c$ (cm)")
    aH.set_ylabel(r"$\langle v_x \rangle_{T_F}$ (cm/s)")
    aH.set_title(rf"horizontal phase space (faint: last {htrail:g} s, bold: last {hhead:g} s)")
    aH.legend(loc="lower left", frameon=False)
    tlab = aH.text(0.02, 0.97, "", transform=aH.transAxes, fontsize=12, va="top")

    xl = [aX.plot([], [], color=c, lw=1.4)[0] for c in COLS]
    ul = [aU.plot([], [], color=c, lw=1.2)[0] for c in COLS]
    for ax in (aX, aU):
        ax.axhline(0, color="0.85", lw=0.6)
    aX.set_ylim(np.nanmin(hx[sk]) - 0.03, np.nanmax(hx[sk]) + 0.03)
    aU.set_ylim(np.nanmin(sv[sk]) * 1.15, np.nanmax(sv[sk]) * 1.15)
    aX.set_ylabel(r"$x - x_c$ (cm)"); aU.set_ylabel(r"$\langle v_x \rangle_{T_F}$ (cm/s)")
    aU.set_xlabel(r"$t$ (s)")
    aX.set_title(rf"position and velocity, last {twin:g} s")
    aX.tick_params(labelbottom=False)
    nht, nhh = int(htrail / TF), max(1, int(hhead / TF))
    ntw = int(twin / TF)

    def update(i):
        t = ts[i]
        js = int(np.searchsorted(st, t))
        for k in range(2):
            aa = np.arange(max(0, js - nht), js); aa = aa[sk[aa]] if aa.size else aa
            htr[k].set_data(hx[aa, k], sv[aa, k])
            bb = np.arange(max(0, js - nhh), js)
            hhd[k].set_data(hx[bb, k], sv[bb, k])
            if js > 0:
                hdot[k].set_data([hx[js - 1, k]], [sv[js - 1, k]])
            cc = np.arange(max(0, js - ntw), js)
            xl[k].set_data(st[cc], hx[cc, k])
            ul[k].set_data(st[cc], sv[cc, k])
        aX.set_xlim(max(0.0, t - twin), max(twin, t))
        tlab.set_text(rf"$t = {t:5.2f}$ s")
        return []

    _save(fig, update, len(ts), out, fps)


def render_bounce(w, out, fps=30, trail_TF=2.0, ywin_TF=4.0, nclock=8, half=0.45,
                  frame="bath", gamma=None):
    """Slow motion of a short window: both drops at true scale on the true
    surface, vertical phase space, impact clock and y(t) against the drive.
    frame="bath": heights in the vibrating bath frame (gravity g0(1+G sin Wt)).
    frame="lab":  heights in the stationary lab frame; the bath moves as
    z_b(t) = -(G g0/W^2) sin Wt, so free flights are parabolas."""
    style()
    te, eta, fx, fy = w["te"], w["eta"], w["fx"], w["fy"]
    tt, yy, vy, ee = w["tt"], w["yy"], w["vy"], w["ee"]
    om = 2 * np.pi * db.F_DRIVE
    zr = yy - cw.R
    imp_t, imp_ph = [], []
    for k in range(2):
        c = yy[:, k] - cw.R - ee[:, k]
        on = np.where((c[:-1] > 0) & (c[1:] <= 0))[0] + 1
        imp_t.append(tt[on]); imp_ph.append((om * tt[on]) % (4 * np.pi))

    lab = frame == "lab"
    A = gamma * db.G0 / om ** 2 if lab else 0.0          # bath displacement amplitude
    zb = lambda t: -A * np.sin(om * t)                    # noqa: E731
    if lab:
        eta = eta + zb(te)[:, None]
        fy = fy + zb(te)[:, None]
        zr = zr + zb(tt)[:, None]
        vy = vy - A * om * np.cos(om * tt)[:, None]

    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.25, 0.9], hspace=0.42, wspace=0.22,
                          top=0.96, bottom=0.06, left=0.07, right=0.97)
    aZ = [fig.add_subplot(gs[0, k]) for k in range(2)]
    aV = fig.add_subplot(gs[1, 0])
    aC = fig.add_subplot(gs[1, 1], projection="polar")
    aY = fig.add_subplot(gs[2, :])

    # true-scale views centred on each drop's mean position in the window
    from matplotlib.patches import Circle
    circ, surfz, fills = [], [], []
    ytop = np.nanmax(zr) + 2 * cw.R + 0.02
    for k in range(2):
        xc = float(np.mean(fx[:, k]))
        m = (X > xc - half - 0.05) & (X < xc + half + 0.05)
        ax = aZ[k]
        line, = ax.plot(X[m], eta[0][m], color="#3a3ad0", lw=1.5)
        circ.append(ax.add_patch(Circle((fx[0, k], fy[0, k]), cw.R, color=COLS[k], zorder=5)))
        ax.set_xlim(xc - half, xc + half); ax.set_ylim(-0.06, ytop)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x$ (cm)"); ax.set_ylabel(r"$z$ (cm)")
        ax.set_title(rf"{NAMES[k]} drop, true scale")
        surfz.append((m, line))

    # vertical phase space
    vtr = [aV.plot([], [], color=c, lw=0.7, alpha=0.3)[0] for c in COLS]
    vhd = [aV.plot([], [], color=c, lw=1.8)[0] for c in COLS]
    vdot = [aV.plot([], [], "o", color=c, ms=6)[0] for c in COLS]
    aV.set_xlim(np.nanmin(zr) - 0.01, np.nanmax(zr) + 0.01)
    aV.set_ylim(np.nanmin(vy) * 1.1, np.nanmax(vy) * 1.1)
    aV.set_xlabel(r"$y - R$ (cm, %s frame)" % frame); aV.set_ylabel(r"$v_y$ (cm/s, %s frame)" % frame)
    aV.set_title(rf"vertical phase space (last {trail_TF:g}\,$T_F$)")

    # impact clock (one revolution = one Faraday period)
    clk = [aC.scatter([], [], s=55, color=c, zorder=3) for c in COLS]
    aC.set_ylim(0, 1.15); aC.set_yticks([])
    aC.set_theta_zero_location("N"); aC.set_theta_direction(-1)
    aC.set_xticks(np.arange(4) * np.pi / 2)
    aC.set_xticklabels([r"$0$", r"$T_F/4$", r"$T_F/2$", r"$3T_F/4$"])
    for rr in (0.75, 1.0):
        aC.plot(np.linspace(0, 2 * np.pi, 200), np.full(200, rr), color="0.85", lw=0.8)
    hand, = aC.plot([0, 0], [0, 1.1], color="0.5", lw=1.0)
    aC.set_title(rf"impact clock (last {nclock} impacts; inner: left, outer: right)")

    # y(t) against the drive
    ytr = [aY.plot([], [], color=c, lw=1.6, label=rf"{NAMES[k]}")[0] for k, c in enumerate(COLS)]
    gline, = aY.plot([], [], color="0.55" if lab else "0.75", lw=1.2 if lab else 1.0,
                     label=r"bath surface (lab frame)" if lab else r"bath acceleration")
    ymin, ymax = np.nanmin(zr), np.nanmax(zr)
    if lab:
        ymin = min(ymin, -A)
    aY.set_xlim(-ywin_TF, 0); aY.set_ylim(ymin - 0.01, ymax + 0.01)
    aY.set_xlabel(r"$(t - t_{\mathrm{now}})/T_F$"); aY.set_ylabel(r"$y - R$ (cm, %s frame)" % frame)
    aY.legend(loc="upper left", ncol=3, frameon=False)
    tlab = aY.text(0.99, 0.92, "", transform=aY.transAxes, ha="right", fontsize=12)
    speed = (te[1] - te[0]) * fps

    dt_rec = tt[1] - tt[0]
    ntr, nyw = int(trail_TF * TF / dt_rec), int(ywin_TF * TF / dt_rec)
    shades = np.linspace(0.2, 1.0, nclock)

    def update(i):
        t = te[i]
        j = int(np.searchsorted(tt, t))
        for k in range(2):
            m, line = surfz[k]
            line.set_ydata(eta[i][m])
            circ[k].center = (fx[i, k], fy[i, k])
            a = max(0, j - ntr)
            vtr[k].set_data(zr[max(0, j - 5 * ntr):j + 1, k], vy[max(0, j - 5 * ntr):j + 1, k])
            vhd[k].set_data(zr[a:j + 1, k], vy[a:j + 1, k])
            vdot[k].set_data([zr[j, k]], [vy[j, k]])
            q = np.where(imp_t[k] <= t)[0][-nclock:]
            th = imp_ph[k][q] / 2.0
            clk[k].set_offsets(np.column_stack([th, np.full(th.size, (0.75, 1.0)[k])]))
            rgba = np.tile(matplotlib.colors.to_rgba(COLS[k]), (th.size, 1))
            if th.size:
                rgba[:, 3] = shades[-th.size:]
            clk[k].set_facecolor(rgba); clk[k].set_edgecolor("none")
            a = max(0, j - nyw)
            ytr[k].set_data((tt[a:j + 1] - t) / TF, zr[a:j + 1, k])
        ph = (om * t) % (4 * np.pi) / 2.0
        hand.set_data([ph, ph], [0, 1.1])
        a = max(0, j - nyw)
        tw = tt[a:j + 1]
        if lab:
            gline.set_data((tw - t) / TF, zb(tw))
        else:
            gline.set_data((tw - t) / TF, ymin + (ymax - ymin) * (0.5 + 0.45 * np.sin(om * tw)))
        tlab.set_text(rf"$t = {t:6.3f}$ s  (playback $\times{speed:.3f}$)")
        return []

    _save(fig, update, len(te), out, fps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--zeta", type=float, default=0.2)
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--T", type=float, default=30.0)
    ap.add_argument("--tc", type=float, default=0.0049)
    ap.add_argument("--layout", default="overview,bounce", help="comma list of: overview, sync, horizontal, bounce, bounce_lab")
    ap.add_argument("--window", type=float, nargs=2, default=(12.0, 13.0),
                    help="slow-motion window [t0, t1] (s) for the bounce animation")
    a = ap.parse_args()
    case = f"g{a.frac:.2f}_z{a.zeta:.2f}_C{a.C:.2f}_T{a.T:.0f}"
    base = os.path.join(cw.OUT, f"two_{case}")
    starts = (XC[0] - 0.03, XC[1] + 0.05)
    heights = (0.05, 0.03)
    for lay in a.layout.split(","):
        if lay == "overview":
            if os.path.exists(base + ".npz"):
                rec = dict(np.load(base + ".npz"))
            else:
                rec = record(a.frac, a.zeta, a.C, a.T, a.tc, starts, heights)
                np.savez_compressed(base + ".npz", **rec)
            out = base + "_overview.mp4"
            render_overview(rec, out)
        elif lay == "sync":
            rec = dict(np.load(base + ".npz"))
            out = base + "_sync.mp4"
            render_sync(rec, out)
        elif lay == "horizontal":
            rec = dict(np.load(base + ".npz"))
            out = base + "_horizontal.mp4"
            render_horizontal(rec, out)
        else:
            wn = base + f"_win{a.window[0]:g}-{a.window[1]:g}.npz"
            if os.path.exists(wn):
                w = dict(np.load(wn))
            else:
                w = record_window(a.frac, a.zeta, a.C, a.tc, starts, heights, *a.window)
                np.savez_compressed(wn, **w)
            fr = "lab" if lay == "bounce_lab" else "bath"
            out = base + f"_bounce{a.window[0]:g}-{a.window[1]:g}" + ("_lab" if fr == "lab" else "") + ".mp4"
            render_bounce(w, out, frame=fr, gamma=a.frac * db.GAMMA_F)
        print("wrote", out, flush=True)
