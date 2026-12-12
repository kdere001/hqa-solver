"""
Two trapped droplets bouncing vertically IN phase vs OUT of phase.

WHY THIS FILE EXISTS
--------------------
With the line load set to F/W (channel_lineload.py), the free-bouncing model
traps both droplets.  The next question is whether the two oscillators interact
through the wave field, and whether that depends on their VERTICAL phase: a
droplet locked into a (3,1) bounce can sit in any of three impact slots
relative to the drive, so two droplets can land together or staggered.

The slot cannot be imposed -- the bounce phase-locks to the drive after a
transient -- so the right droplet is released from a range of heights, the
relative impact phase is MEASURED after the transient, and the runs are sorted
into in-phase and out-of-phase pairs.

Setup: channel model of channel_lineload.py (3D drop mass / W, W = 1.5 lambda_F,
own t_c, dashpot zeta, Molacek-Bush contact drag), Galerkin mapped pool,
silicone, nu = 0.16 (viscosity on), droplets at the side-cavity floors with the
right one offset by +0.02 cm so the mirror symmetry is broken.

Recorded: x, vx, y of both droplets (40 samples per drive period), contact
flags every step, and a strobed wave field eta(x) once per Faraday period at a
fixed drive phase (the spacetime diagram).

Run:
    python experiments/two_droplet_experiment/channel_phase.py --run 0.05
    python experiments/two_droplet_experiment/channel_phase.py --report
    python experiments/two_droplet_experiment/channel_phase.py --plot
"""
import argparse
import glob
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                       # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           os.path.join(_ROOT, "experiments", "trapped_walker_experiment"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import channel_lineload as cl                                             # noqa: E402
import damped_bounce as db                                                # noqa: E402
from mode_classifier import impacts_from_contact                         # noqa: E402

W, FRAC, T_C, ZETA = 1.5, 0.90, 0.0045, 0.3
H_LEFT, DX_RIGHT = 0.05, 0.02
T_RUN = 20.0
R = cl.R
F = db.F_DRIVE
STEPS_PER_PERIOD = int(round(1.0 / (F * db.DT)))      # 400
TF_STEPS = 2 * STEPS_PER_PERIOD                       # one Faraday period


def name(h_right, dx_right=DX_RIGHT, which="both"):
    tag = "" if (dx_right == DX_RIGHT and which == "both") else f"_dx{dx_right:+.3f}_{which}"
    if (FRAC, T_C, ZETA) != (0.90, 0.0045, 0.3):
        tag += f"_g{FRAC:.3f}_tc{T_C*1e3:.1f}_z{ZETA:.2f}"
    return os.path.join(_HERE, f"channel_phase_h{h_right:.3f}{tag}.npz")


def run(h_right, T=T_RUN, dx_right=DX_RIGHT, which="both"):
    """which = "both" | "left" | "right" (single-droplet mirror controls)."""
    gamma = FRAC * db.GAMMA_F
    pool, heff = db.build_pool()
    xl, xr = db.cavity_centres(heff)
    xs, hs = [xl, xr + dx_right], [H_LEFT, h_right]
    if which == "left":
        xs, hs = xs[:1], hs[:1]
    elif which == "right":
        xs, hs = xs[1:], hs[1:]
    wave, drops, _ = cl.build_free(gamma, W, T_C, ZETA, xs, hs)
    nd = len(xs)
    n = int(round(T / db.DT))
    every = STEPS_PER_PERIOD // 40
    nrec = n // every + 1
    rec = {k: np.full((nrec, nd), np.nan) for k in ("x", "vx", "y")}
    t_rec = np.full(nrec, np.nan)
    tc = np.empty(n)
    con = np.zeros((n, nd), bool)
    strobe, t_strobe = [], []
    j = 0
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
        tc[i] = wave.t
        con[i] = [d.contact for d in drops.drops]
        if not np.isfinite(wave.eta).all():
            print(f"[h={h_right}] BLEW UP at {wave.t:.3f}", flush=True)
            break
        if i % every == 0:
            t_rec[j] = wave.t
            for k, d in enumerate(drops.drops):
                rec["x"][j, k], rec["vx"][j, k], rec["y"][j, k] = d.x, d.vx, d.y
            j += 1
        if i % TF_STEPS == 0:
            strobe.append(wave.eta.copy())
            t_strobe.append(wave.t)
        if i % int(2.0 / db.DT) == 0:
            print(f"[h={h_right}] t = {wave.t:5.2f}  x = "
                  + " ".join(f"{d.x:+.4f}" for d in drops.drops), flush=True)
    last = i + 1
    np.savez_compressed(name(h_right, dx_right, which), h_right=h_right, gamma=gamma, T=T,
                        dx_right=dx_right, which=which,
                        t=t_rec[:j], tc=tc[:last], contact=con[:last],
                        strobe=np.array(strobe), t_strobe=np.array(t_strobe),
                        X=db.X, **{k: v[:j] for k, v in rec.items()})


# ---------------------------------------------------------------- analysis

def impacts(r, k):
    return impacts_from_contact(r["tc"], r["contact"][:, k])


def mode_period(imp, t0):
    """Repeat time of the impact sequence, in drive periods (median gap
    pattern): for (3,1) it is 3."""
    gaps = np.diff(imp[imp > t0]) * F
    return float(np.median(gaps)) if gaps.size else np.nan


def relative_phase(r, t0_frac=0.3):
    """For each left impact after the transient, the delay to the next right
    impact as a fraction of the mode period (0 = together, 0.5 = staggered).
    Returns (times, phase) and the period in drive periods."""
    t_end = r["t"][-1]
    t0 = t0_frac * t_end
    il, ir = impacts(r, 0), impacts(r, 1)
    P = mode_period(il, t0)
    Ts = P / F
    out_t, out_p = [], []
    for a in il[il > t0]:
        nxt = ir[ir >= a - 0.5 * Ts]
        if nxt.size == 0:
            break
        d = (nxt[0] - a) / Ts
        out_t.append(a)
        out_p.append(((d + 0.5) % 1.0) - 0.5)          # wrap to [-0.5, 0.5)
    return np.array(out_t), np.array(out_p), P


def summary(r):
    t, x = r["t"], r["x"]
    late = t > 0.5 * t[-1]
    tt, ph, P = relative_phase(r)
    ph_late = ph[tt > 0.5 * t[-1]] if ph.size else ph
    xl = x[:, 0] - x[0, 0]
    xr = x[:, 1] - x[0, 1]
    c = np.corrcoef(-xl[late], xr[late])[0, 1] if np.ptp(xl[late]) and np.ptp(xr[late]) else np.nan
    a = np.abs(x)
    out = ((a < db.SIDE[0]) | (a > db.SIDE[1])).mean(0)
    return dict(P=P, phase=float(np.median(np.abs(ph_late))) if ph_late.size else np.nan,
                phase_spread=float(np.std(ph_late)) if ph_late.size else np.nan,
                osc=np.ptp(x[late], axis=0), out=out, corr=c,
                eta=float(np.abs(r["strobe"]).max()))


def report():
    print(f"{'h_right':>7} {'period':>6} {'|dphi|':>6} {'spread':>6} {'osc L':>7} "
          f"{'osc R':>7} {'out L':>6} {'out R':>6} {'corr(-xL,xR)':>12} {'eta max':>8}")
    for p in sorted(glob.glob(os.path.join(_HERE, "channel_phase_h*.npz"))):
        r = np.load(p)
        if r["x"].shape[1] < 2 or "_dx" in p:
            continue
        s = summary(r)
        print(f"{float(r['h_right']):7.3f} {s['P']:6.2f} {s['phase']:6.3f} "
              f"{s['phase_spread']:6.3f} {s['osc'][0]:7.4f} {s['osc'][1]:7.4f} "
              f"{s['out'][0]:6.1%} {s['out'][1]:6.1%} {s['corr']:12.2f} {s['eta']:8.5f}")


# -------------------------------------------------------------------- plot

def plot(h_in=None, h_out=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {float(np.load(p)["h_right"]): np.load(p)
            for p in sorted(glob.glob(os.path.join(_HERE, "channel_phase_h*.npz")))
            if "_dx" not in p}
    summ = {h: summary(r) for h, r in runs.items()}
    if h_in is None:
        h_in = min(summ, key=lambda h: summ[h]["phase"])
    if h_out is None:
        h_out = max(summ, key=lambda h: summ[h]["phase"])
    picks = [("in phase", h_in), ("out of phase", h_out)]

    fig, ax = plt.subplots(4, 2, figsize=(12, 13),
                           gridspec_kw=dict(height_ratios=[1, 1, 1.6, 0.8]))
    cols = ("#c0392b", "#1f4e79")
    for c, (lab, h) in enumerate(picks):
        r, s = runs[h], summ[h]
        t, y, x = r["t"], r["y"], r["x"]
        # (a) vertical motion over 6 drive periods late in the run
        t1 = t[-1] - 6.0 / F
        m = t >= t1
        for k, nm in enumerate(("left", "right")):
            ax[0, c].plot((t[m] - t1) * F, (y[m, k] - R) * 1e4, color=cols[k], lw=1.2,
                          label=f"{nm} droplet")
        ax[0, c].set_xlabel("time  [drive periods]")
        ax[0, c].set_ylabel("height of droplet base  [µm]")
        ax[0, c].set_title(f"{lab}:  |Δφ| = {s['phase']:.2f} of the bounce period "
                           f"(right released from {h*10:.1f} mm)", fontsize=10)
        ax[0, c].legend(fontsize=8, loc="upper right")
        # (b) horizontal motion about the start, left mirrored
        ax[1, c].plot(t, -(x[:, 0] - x[0, 0]) * 10, color=cols[0], lw=1.0,
                      label="left, mirrored  −(x−x₀)")
        ax[1, c].plot(t, (x[:, 1] - x[0, 1]) * 10, color=cols[1], lw=1.0,
                      label="right  x−x₀")
        ax[1, c].set_xlabel("t  [s]")
        ax[1, c].set_ylabel("displacement  [mm]")
        ax[1, c].legend(fontsize=8)
        # (c) strobed wave field, one row per Faraday period
        S = r["strobe"]
        Xg = r["X"]
        vmax = np.percentile(np.abs(S), 99.5) * 1e4
        im = ax[2, c].imshow(S * 1e4, aspect="auto", origin="lower", cmap="RdBu_r",
                             vmin=-vmax, vmax=vmax,
                             extent=[Xg[0], Xg[-1], r["t_strobe"][0], r["t_strobe"][-1]])
        for k in range(2):
            ax[2, c].plot(x[:, k], t, color="k", lw=0.6)
        for xw in (-2.1, -0.9, -0.5, 0.5, 0.9, 2.1):
            ax[2, c].axvline(xw, color="0.5", lw=0.5, ls=":")
        ax[2, c].set_xlim(-2.6, 2.6)
        ax[2, c].set_xlabel("x  [cm]")
        ax[2, c].set_ylabel("t  [s]")
        fig.colorbar(im, ax=ax[2, c], label="η  [µm], strobed once per Faraday period")
        # (d) relative impact phase over time
        tt, ph, _ = relative_phase(r, t0_frac=0.0)
        ax[3, c].plot(tt, ph, ".", ms=2, color="0.2")
        ax[3, c].set_ylim(-0.55, 0.55)
        ax[3, c].axhline(0, color="0.7", lw=0.5)
        ax[3, c].set_xlabel("t  [s]")
        ax[3, c].set_ylabel("Δφ  [bounce periods]")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(_HERE, f"channel_phase.{ext}")
        fig.savefig(p, dpi=150)
        print("wrote", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=float, metavar="H_RIGHT")
    ap.add_argument("--T", type=float, default=T_RUN)
    ap.add_argument("--dx", type=float, default=DX_RIGHT, help="offset of the right droplet")
    ap.add_argument("--which", default="both", choices=("both", "left", "right"))
    ap.add_argument("--frac", type=float, default=FRAC, help="gamma / gamma_F")
    ap.add_argument("--tc", type=float, default=T_C)
    ap.add_argument("--zeta", type=float, default=ZETA)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--pick", nargs=2, type=float, default=None,
                    metavar=("H_IN", "H_OUT"))
    a = ap.parse_args()
    FRAC, T_C, ZETA = a.frac, a.tc, a.zeta
    if a.run is not None:
        run(a.run, a.T, a.dx, a.which)
    if a.report:
        report()
    if a.plot:
        plot(*(a.pick or (None, None)))
