"""Phase 1b analysis: three cavities, phase 85, 0.87 Gamma_F, 100 s.
Per run and drop, over the late window (t >= 50 s), on x strobed once per T_F:
  mean, half-amplitude (ptp/2), max |<v_x>_TF|, period (T_F, zero crossings).
Pairs: horizontal phase difference from the analytic signal of x - mean.
  dphi ~ pi  -> mirror synchronised (opposite directions in step)
  dphi ~ 0   -> in phase;  lock = |<exp(i dphi)>| (1 locked, 0 drifting)
Also writes p1b_traces.png (x - mean, both drops, every run)."""
import glob, json, os
import numpy as np
from scipy.signal import hilbert
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
TF = 0.025
T0 = 50.0


def strobe(r):
    t, x = r["t"], r["x"]
    ts = np.arange(t[0], t[-1], TF)
    xs = np.stack([np.interp(ts, t, x[:, k]) for k in range(x.shape[1])], 1)
    return ts, xs, np.gradient(xs, TF, axis=0)


def period(ts, y):
    zc = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    return np.diff(ts[zc]).mean() / TF if zc.size > 2 else np.nan


runs = sorted(glob.glob(os.path.join(HERE, "three_*_ph85_*_T100.npz")))
fig, axes = plt.subplots(len(runs), 1, figsize=(11, 1.6 * len(runs)), sharex=True)
axes = np.atleast_1d(axes)
print(f"late window t >= {T0:g} s; amplitude = ptp/2 (cm); v = max |<v_x>_TF| (cm/s)")
print(f"{'run':38s} {'drop':>4s} {'inside':>6s} {'mean':>8s} {'amp':>7s} {'v':>6s} {'per':>6s}")
for ax, f in zip(axes, runs):
    r = np.load(f)
    name = str(r["name"])
    ts, xs, vs = strobe(r)
    late = ts >= T0
    nd = xs.shape[1]
    ys = []
    for k in range(nd):
        y = xs[late, k] - xs[late, k].mean()
        ys.append(y)
        print(f"{name.replace('three_', '').replace('_N256', '').replace('_G0p87F_ph85_2pi2', ''):38s}"
              f" {k:4d} {r['inside'][:, k].mean():6.2f} {xs[late, k].mean():+8.4f}"
              f" {np.ptp(y) / 2:7.4f} {np.abs(vs[late, k]).max():6.3f} {period(ts[late], y):6.1f}")
        ax.plot(ts, xs[:, k] - xs[late, k].mean(), lw=0.6, color=("C3", "k")[k] if nd == 2 else "k")
    if nd == 2 and min(np.ptp(y) for y in ys) > 1e-3:
        dphi = np.angle(hilbert(ys[0]) * np.conj(hilbert(ys[1])))
        R = np.abs(np.mean(np.exp(1j * dphi)))
        m = np.angle(np.mean(np.exp(1j * dphi)))
        print(f"{'':38s} pair: dphi = {m:+.2f} rad ({np.degrees(m):+.0f} deg), lock = {R:.2f}")
    elif nd == 2:
        print(f"{'':38s} pair: static (no phase defined)")
    ax.set_ylabel(r"$x-\bar x$", fontsize=8)
    ax.text(0.01, 0.8, name, transform=ax.transAxes, fontsize=7)
axes[-1].set_xlabel("t (s)")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "p1b_traces.png"), dpi=110)
