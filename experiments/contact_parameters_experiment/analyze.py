"""
Classification of the flat-bath runs (runs/*.npz written by flatbath.py).

Per run, over the LATE window t > T/2 (default):
  label     force_law_experiment/mode_classifier.classify on delta>0 onsets
  ipp       impacts per drive period;  f2 = fraction of intervals in 2 +- 0.25 T_d
  phase     drive phase of each impact, phi = 2 pi f t mod 2 pi (g = g0(1+G sin phi));
            circular mean and circular std
  period    smallest p <= 16 drive periods with max|s_{i+p} - s_i| < tol for the
            once-per-drive-period strobe s = (y, vy/Omega); tol = 20 um (walkers carry a ~1-8 um
            modulation at v/dx from the footprint moving over the grid).
            p = 0 means aperiodic within tol; 'closure' is min_p of that max error
  drift     v_net = net displacement / time (late window); mean|vx|; walking if
            |v_net| > 0.15 cm/s and every 1-s window in the late half has the same
            sign and |v| > 0.1 cm/s
  regime    '(m,n)' if classify finds it AND the strobe is periodic (closed to
            20 um); '(m,n)~' if classify finds it (loose tolerance 0.12 m T_d)
            but the strobe is NOT closed: impact intervals stay near the mode
            but the impact phase drifts (unlocked / modulated / slow transient);
            (m,n) is then reduced, e.g. (4,2)~ -> (2,1)~.  'irregular' otherwise.
"""
import glob
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import flatbath as fb                                                    # noqa: E402
from mode_classifier import classify                                     # noqa: E402

OM = 2 * np.pi * fb.F_DRIVE


def circ(ph):
    z = np.mean(np.exp(1j * ph))
    Rr = np.abs(z)
    return float(np.angle(z) % (2 * np.pi)), float(np.sqrt(-2 * np.log(max(Rr, 1e-12))))


def strobe_period(S, tol=2e-3, pmax=16):
    """S: (n, 2) array of (y, vy/Omega) in cm."""
    best = (0, np.inf)
    errs = []
    for p in range(1, pmax + 1):
        if S.shape[0] <= p + 4:
            break
        e = np.max(np.abs(S[p:] - S[:-p]))
        errs.append(e)
        if e < tol and best[0] == 0:
            best = (p, e)
    closure = min(errs) if errs else np.inf
    return best[0], closure


def analyze(r, late=0.5):
    T = float(r["T"])
    t0 = late * T
    on = r["on_c"]
    on_l = on[on > t0]
    lab, info = classify(on_l, fb.F_DRIVE, discard=0.0) if on_l.size >= 6 else ("no bouncing", {})
    out = dict(label=lab)
    if on_l.size > 2:
        gaps = np.diff(on_l) * fb.F_DRIVE
        out["ipp"] = (on_l.size - 1) / ((on_l[-1] - on_l[0]) * fb.F_DRIVE)
        out["f2"] = float(np.mean(np.abs(gaps - 2) < 0.25))
        out["gaps"] = gaps
        ph = (OM * on_l) % (2 * np.pi)
        out["phase_mean"], out["phase_std"] = circ(ph)
        out["phases"] = ph
    else:
        out.update(ipp=0.0, f2=0.0, gaps=np.array([]), phase_mean=np.nan,
                   phase_std=np.nan, phases=np.array([]))
    st = r["strobe"]
    m = st[:, 0] > t0
    S = np.column_stack([st[m, 3], st[m, 4] / OM])
    p, clo = strobe_period(S)
    out["period"], out["closure"] = p, clo
    rec = r["rec"]
    mm = rec[:, 0] > t0
    t, x, vx = rec[mm, 0], rec[mm, 1], rec[mm, 2]
    out["v_net"] = float((x[-1] - x[0]) / (t[-1] - t[0])) if t.size > 2 else np.nan
    out["mean_abs_vx"] = float(np.mean(np.abs(vx))) if t.size else np.nan
    out["mean_vx"] = float(np.mean(vx)) if t.size else np.nan
    out["x_ptp_all"] = float(np.ptp(rec[:, 1]))
    # 1-s window velocities
    wv = []
    edges = np.arange(t0, T + 1e-9, 1.0)
    for a, b in zip(edges[:-1], edges[1:]):
        w = (t >= a) & (t < b)
        if w.sum() > 2:
            wv.append((x[w][-1] - x[w][0]) / (t[w][-1] - t[w][0]))
    wv = np.array(wv)
    out["win_v"] = wv
    out["walking"] = bool(wv.size >= 2 and abs(out["v_net"]) > 0.15
                          and (np.all(wv > 0.1) or np.all(wv < -0.1)))
    # per-flight apex of clearance
    yy, ee = rec[mm, 3], rec[mm, 5]
    R = float(r["R"])
    out["clr_med"] = float(np.median(yy - R - ee)) if yy.size else np.nan
    # regime
    if lab.startswith("("):
        if p > 0:
            out["regime"] = lab
        else:                       # unlocked: report the reduced ratio n/m
            m_, n_ = info["m"], info["n"]
            g_ = np.gcd(m_, n_)
            out["regime"] = f"({m_ // g_},{n_ // g_})~"
    elif lab == "no bouncing":
        out["regime"] = "no bouncing"
    else:
        out["regime"] = "irregular"
    out["blew_up"] = float(r["blew_up"])
    return out


def load_all(pattern="*.npz", late=0.5):
    rows = []
    for p in sorted(glob.glob(os.path.join(fb.RUNS, pattern))):
        r = np.load(p, allow_pickle=True)
        a = analyze(r, late)
        a.update(file=os.path.basename(p), R=float(r["R"]), t_c=float(r["t_c"]),
                 zeta=float(r["zeta"]), frac=float(r["frac"]), load=str(r["load"]),
                 T=float(r["T"]), vx0=float(r["vx0"]), dt=float(r["dt"]),
                 drag=bool(r["drag"]), L=float(r["L"]), dx=float(r["dx"]))
        rows.append(a)
    return rows


def table(rows):
    hdr = (f"{'file':>44} {'G/GF':>6} {'regime':>10} {'ipp':>6} {'f2':>5} "
           f"{'ph':>5} {'phsd':>5} {'per':>3} {'clos':>8} {'v_net':>7} "
           f"{'<|vx|>':>7} {'walk':>4}")
    lines = [hdr]
    for a in rows:
        lines.append(f"{a['file'][:44]:>44} {a['frac']:6.3f} {a['regime']:>10} "
                     f"{a['ipp']:6.3f} {a['f2']:5.2f} {a['phase_mean']:5.2f} "
                     f"{a['phase_std']:5.2f} {a['period']:3d} {a['closure']:8.1e} "
                     f"{a['v_net']:+7.3f} {a['mean_abs_vx']:7.3f} "
                     f"{'W' if a['walking'] else '':>4}"
                     + ("  BLEW" if np.isfinite(a['blew_up']) else ""))
    return "\n".join(lines)


if __name__ == "__main__":
    pat = sys.argv[1] if len(sys.argv) > 1 else "*.npz"
    rows = load_all(pat)
    rows.sort(key=lambda a: (a["load"], a["R"], a["t_c"], a["zeta"], a["file"]))
    print(table(rows))
