"""G2 analysis: Galerkin, three cavities, 2026 force, phase 80, 0.91 Gamma_F, 100 s.
Per run: start (right drop x0, or 'paper'), extra contact delay dp of the right drop
(steps; 400 = one drive period = alternating bounce), late window t >= 50 s:
  half-amplitude and period of each drop, final horizontal phase difference
  dphi (deg; 180 = mirror, 0 = in phase), lock |<e^{i dphi}>|, and t_lock = first
  time after which the smoothed dphi stays within 20 deg of its final value.
Figure g2_dphi.png: dphi(t) for every run."""
import glob, os
import numpy as np
from scipy.signal import hilbert
from scipy.ndimage import uniform_filter1d
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
TF = 0.025


def label(b):
    dp = int(b.split("_dp")[1].split("_")[0].replace(".npz", "")) if "_dp" in b else 0
    st = b.split("_xR")[1].replace(".npz", "").replace("p", ".") if "_xR" in b else "paper"
    return dp, st


def analyse(p):
    r = np.load(p)
    t, x = r["t"], r["x"]
    ts = np.arange(t[0], t[-1], TF)
    xs = np.stack([np.interp(ts, t, x[:, k]) for k in range(2)], 1)
    out = [k for k in range(2) if (~r["inside"][:, k]).any()]
    late = ts >= 50
    ys = [xs[:, k] - xs[late, k].mean() for k in range(2)]
    amps = [np.ptp(y[late]) / 2 for y in ys]
    pers = []
    for y in ys:
        zc = np.where((y[late][:-1] < 0) & (y[late][1:] >= 0))[0]
        pers.append(np.diff(ts[late][zc]).mean() / TF if zc.size > 2 else np.nan)
    if out or min(amps) < 0.0025:
        return dict(out=out, amps=amps, pers=pers, ts=ts, dphi=None)
    z = np.exp(1j * np.angle(hilbert(ys[0]) * np.conj(hilbert(ys[1]))))
    m = z[late].mean()
    zs = uniform_filter1d(z.real, 400) + 1j * uniform_filter1d(z.imag, 400)   # ~10 s window
    dev = np.abs(np.angle(zs * np.conj(m)))
    bad = np.where(dev > np.radians(20))[0]
    tl = ts[bad[-1]] if bad.size else 0.0
    return dict(out=out, amps=amps, pers=pers, ts=ts, dphi=np.degrees(np.angle(zs)),
                fin=np.degrees(np.angle(m)), lock=abs(m), tlock=tl)


files = sorted(glob.glob(os.path.join(HERE, "three_g_N256_nd2_G0p91F_ph80_2pi_paper_T100*.npz")))
rows = sorted(((label(os.path.basename(f)), analyse(f)) for f in files), key=lambda r: (r[0][0], r[0][1]))
print(f"{'dp':>4} {'start':>6}  {'amp L':>6} {'amp R':>6} {'per L':>6} {'per R':>6}  {'dphi':>6} {'lock':>5} {'t_lock':>7}")
fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
for (dp, st), d in rows:
    if d["dphi"] is None:
        tag = f"EXIT{d['out']}" if d["out"] else "a drop is static"
        print(f"{dp:>4} {st:>6}  {d['amps'][0]:6.3f} {d['amps'][1]:6.3f}  {tag}")
        continue
    print(f"{dp:>4} {st:>6}  {d['amps'][0]:6.3f} {d['amps'][1]:6.3f} {d['pers'][0]:6.1f} {d['pers'][1]:6.1f}"
          f"  {d['fin']:+6.0f} {d['lock']:5.2f} {d['tlock']:7.1f}")
    a = ax[0] if st != "paper" else ax[1]
    a.plot(d["ts"], (d["dphi"] + 90) % 360 - 90, lw=1, label=f"dp {dp}, start {st}")
for a, ttl in zip(ax, ("horizontal start offsets (right drop x0)", "vertical offsets (paper starts)")):
    a.set_ylim(-95, 275); a.set_yticks([-90, 0, 90, 180, 270]); a.axhline(180, color="0.8", lw=3); a.axhline(0, color="0.8", lw=3)
    a.set_ylabel("phase difference (deg)\n0 = in phase, 180 = mirror"); a.set_title(ttl, fontsize=10); a.legend(fontsize=7, ncol=4)
ax[1].set_xlabel("t (s)")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "g2_dphi.png"), dpi=110)
