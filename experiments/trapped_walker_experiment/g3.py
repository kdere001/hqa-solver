"""G3: free vertical dynamics on the Galerkin three-cavity pool.

G3a  one free drop in the right cavity: scan Gamma/Gamma_F x zeta x C and find
     where it keeps bouncing, stays trapped and walks (moves horizontally).
G3b  longer runs of the candidates from different starts (x0, h0).

Model = cavity_walker.build (F/W_eq line load, spring t_c, dashpot zeta,
Molacek-Bush contact drag C).  Runs are written next to this script.

    python g3.py --run FRAC ZETA C [--T 40] [--x0 0.05] [--h0 0.05]
    python g3.py --table [--T 40]
"""
import argparse, glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cavity_walker as cw          # noqa: E402
import damped_bounce as db          # noqa: E402

cw.OUT = HERE
TF = 2.0 / db.F_DRIVE
XC, (LO, HI) = cw.CAVS["right"]


def run(frac, zeta, C, T, x0, h0):
    cw.run(frac, zeta, 0.0049, x0, T, C=C, cav="right", h0=h0)


def stats(p, t0=10.0):
    r = np.load(p)
    t, x, y, e = r["t"], r["x"][:, 0], r["y"][:, 0], r["e"][:, 0]
    esc = bool(np.any((x < LO) | (x > HI)))
    late = t >= t0
    # bouncing: impacts per drive period and the longest stretch in contact
    tc, con = r["tc"], r["contact"][:, 0]
    lc = tc >= t0
    on = np.where(~con[lc][:-1] & con[lc][1:])[0]
    imp_t = tc[lc][1:][on]
    imp_rate = len(imp_t) / ((tc[lc][-1] - tc[lc][0]) * db.F_DRIVE) if lc.any() else 0
    c = con[lc].astype(int)
    edges = np.flatnonzero(np.diff(np.r_[0, c, 0]))
    longest = (np.diff(edges)[::2].max() * (tc[1] - tc[0]) / TF) if edges.size else 0.0
    ph = (2 * np.pi * db.F_DRIVE * imp_t) % (4 * np.pi)       # impact phase over one T_F
    zbar = np.mean(np.exp(1j * ph / 2)) if ph.size else 0
    # horizontal: x strobed once per T_F
    ts = np.arange(t[late][0], t[-1], TF)
    xs = np.interp(ts, t, x)
    vs = np.gradient(xs, TF)
    yd = xs - xs.mean()
    zc = np.where((yd[:-1] < 0) & (yd[1:] >= 0))[0]
    per = np.diff(ts[zc]).mean() / TF if zc.size > 2 else np.nan
    return dict(frac=float(r["frac"]), zeta=float(r["zeta"]), C=float(r["C"]), x0=float(r["x0"]),
                h0=float(r["h0"]), T=float(t[-1]), esc=esc, imp=imp_rate, stick=longest,
                phase=np.angle(zbar) % (2 * np.pi) * 2, pconc=abs(zbar),
                xmean=xs.mean() - XC, span=np.percentile(xs, 95) - np.percentile(xs, 5),
                vrms=np.sqrt(np.mean(vs ** 2)), per=per, blew=float(r["blew_up"]))


def verdict(d):
    if np.isfinite(d["blew"]):
        return "BLEW"
    if d["esc"]:
        return "ESCAPED"
    if d["stick"] > 4 or d["imp"] < 0.1:
        return "stuck"
    if d["span"] < 0.05:
        return "bounce,still"
    return "WALK" if d["vrms"] > 0.1 else "bounce,jitter"


def table(T):
    rows = [stats(p) for p in sorted(glob.glob(os.path.join(HERE, "cw_*.npz")))]
    rows = [d for d in rows if abs(d["T"] - T) < 1 or T == 0]
    print(f"late window t >= 10 s; span = x p95-p5 (cm); vrms of <v_x>_TF (cm/s); imp = impacts per drive period;\n"
          f"stick = longest contact (T_F); phase = mean impact phase over one T_F (rad, 0..4pi), conc = its concentration")
    print(f"{'G/GF':>5} {'zeta':>4} {'C':>4} {'x0':>6} {'h0':>5} {'verdict':>13} {'imp':>5} {'stick':>5} "
          f"{'phase':>5} {'conc':>4} {'xmean':>6} {'span':>5} {'vrms':>5} {'per':>6}")
    for d in sorted(rows, key=lambda d: (d["C"], d["zeta"], d["frac"], d["x0"], d["h0"])):
        print(f"{d['frac']:5.2f} {d['zeta']:4.2f} {d['C']:4.2f} {d['x0']:+6.3f} {d['h0']:5.3f} {verdict(d):>13} "
              f"{d['imp']:5.2f} {d['stick']:5.1f} {d['phase']:5.2f} {d['pconc']:4.2f} {d['xmean']:+6.3f} "
              f"{d['span']:5.3f} {d['vrms']:5.2f} {d['per']:6.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=3, type=float, metavar=("FRAC", "ZETA", "C"))
    ap.add_argument("--T", type=float, default=40.0)
    ap.add_argument("--x0", type=float, default=0.05)
    ap.add_argument("--h0", type=float, default=db.H0)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.run:
        run(*a.run, a.T, a.x0, a.h0)
    if a.table:
        table(a.T)
