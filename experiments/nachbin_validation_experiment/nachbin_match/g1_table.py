"""G1 census: Galerkin, three cavities, prescribed bounce, paper starts, 30 s.
Per run (late window 20-30 s, x strobed per T_F):
  EXITk   drop k left its cavity (crossed a barrier) at some time
  static  both half-amplitudes < 0.0025 cm
  else    A/B/P: mean half-amplitude (cm) / period (T_F) / pair phase difference
          (deg; 180 = mirror sync, 0 = in phase) with lock |<e^{i dphi}>| (marked * if < 0.9)
Solitary runs: A/P (half-amplitude / period)."""
import glob, os, sys
import numpy as np
from scipy.signal import hilbert

HERE = os.path.dirname(os.path.abspath(__file__))
TF = 0.025


def classify(path):
    r = np.load(path)
    t, x = r["t"], r["x"]
    ts = np.arange(t[0], t[-1], TF)
    xs = np.stack([np.interp(ts, t, x[:, k]) for k in range(x.shape[1])], 1)
    late = ts >= 20.0
    out = [k for k in range(x.shape[1]) if (~r["inside"][:, k]).any()]
    if out:
        return "EXIT" + "".join(str(k) for k in out)
    ys = [xs[late, k] - xs[late, k].mean() for k in range(xs.shape[1])]
    amps = [np.ptp(y) / 2 for y in ys]
    if max(amps) < 0.0025:
        return "static"
    zc = np.where((ys[-1][:-1] < 0) & (ys[-1][1:] >= 0))[0]
    per = np.diff(ts[late][zc]).mean() / TF if zc.size > 2 else np.nan
    if len(ys) == 1:
        return f"{amps[0]:.3f}/{per:.0f}"
    if min(amps) < 0.0025:
        return f"{max(amps):.3f}/{per:.0f}/one"
    z = np.exp(1j * np.angle(hilbert(ys[0]) * np.conj(hilbert(ys[1]))))
    m = np.mean(z)
    lk = "" if abs(m) >= 0.9 else "*"
    return f"{np.mean(amps):.3f}/{per:.0f}/{np.degrees(np.angle(m)):+.0f}{lk}"


def table(nd, ff):
    pat = f"three_g_N256_nd{nd}_G*F_ph*_{ff}_paper_T30.npz"
    rows = {}
    for p in sorted(glob.glob(os.path.join(HERE, pat))):
        b = os.path.basename(p)
        g = float(b.split("_G")[1].split("F_")[0].replace("p", "."))
        ph = int(b.split("_ph")[1].split("_")[0])
        rows[(ph, g)] = classify(p)
    if not rows:
        return
    gs = sorted({k[1] for k in rows}); phs = sorted({k[0] for k in rows})
    print(f"\n{'pair' if nd == 2 else 'solitary'}, force {ff}  (Gamma/Gamma_F across)")
    print(f"{'phase':>6} " + " ".join(f"{g:>16.2f}" for g in gs))
    for ph in phs:
        print(f"{ph:>6} " + " ".join(f"{rows.get((ph, g), '-'):>16}" for g in gs))


if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    table(2, "2pi2"); table(1, "2pi2"); table(2, "2pi"); table(1, "2pi")
