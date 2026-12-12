"""
B3 sweep: bouncing mode vs Gamma/Gamma_F for the axisymmetric (2D bath) and
the 1D bath, same equations, same contact law, same classifier.

Geometries (modal_bath.ModalBath):
  axi_sR     disk a = 10 cm, footprint s = R = 0.035     (m_a/m = 3.39)  PRIMARY 2D
  axi_s1D    disk a = 10 cm, s = 0.0469 (1D baseline s)  (m_a/m = 8.1)
  line_s1D   periodic L = 20 cm, s = 0.0469              (m_a/m = 3.62)  1D baseline
  line_sR    periodic L = 20 cm, s = R                   (m_a/m = 2.0)

Each case: release from rest at y - R = 0.05 cm on a flat bath, T seconds;
labels from damped_bounce.bounce_stats (mode_classifier.classify, first 30% of
impacts discarded, f2 = fraction of intervals within 2 +- 0.25 periods).
Chaos certificate: a twin run released 1e-6 cm higher; d_end = median |y1 - y2|
over the last 10% of the record.  A stable periodic attractor contracts the
perturbation (d_end << 1e-6), chaos amplifies it to O(10-100 um).

Continuation ("ramp") sweeps carry the full wave + drop state from one Gamma to
the next (up and down), as in the experiments' stepwise protocol.

CLI:
  python sweep.py grid  NAME  GEOMS  SETTINGS  FRACS  T        (one process)
  python sweep.py ramp  NAME  GEOM   TC  ZETA   T_STEP
  python sweep.py report
"""
import glob
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           os.path.join(_ROOT, "experiments", "trapped_walker_experiment"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import modal_bath as mb                                              # noqa: E402
from damped_bounce import bounce_stats                               # noqa: E402
from mode_classifier import impacts_from_contact                     # noqa: E402

RES = os.path.join(_HERE, "results")
os.makedirs(RES, exist_ok=True)
D0 = 1e-6
TAU_CAP = np.sqrt(mb.FL["rho"] * mb.FL["R"] ** 3 / mb.FL["sigma"])   # 1.41 ms


def make_bath(geom):
    if geom.startswith("axi_a") or geom.startswith("axi_k") or geom.startswith("line_L"):
        # resolution / domain variants: axi_a16, axi_k250, line_L40 (footprint as primary)
        if geom.startswith("axi_a"):
            return mb.ModalBath("axi", float(geom[5:]), s=mb.FL["R"])
        if geom.startswith("axi_k"):
            return mb.ModalBath("axi", 10.0, s=mb.FL["R"], kmax=float(geom[5:]))
        return mb.ModalBath("line", float(geom[6:]), s=mb.S_1D)
    return {"axi_sR": lambda: mb.ModalBath("axi", 10.0, s=mb.FL["R"]),
            "axi_s1D": lambda: mb.ModalBath("axi", 10.0, s=mb.S_1D),
            "line_s1D": lambda: mb.ModalBath("line", 20.0, s=mb.S_1D),
            "line_sR": lambda: mb.ModalBath("line", 20.0, s=mb.FL["R"])}[geom]()


_GF = {}


def gamma_F(geom):
    if geom not in _GF:
        _GF[geom] = mb.domain_gamma_F(make_bath(geom))[0]
    return _GF[geom]


def stats(r, R, discard=0.3):
    s = bounce_stats(r["t"], r["y"], r["e"], r["tc"], r["contact"], R, discard)
    imp = impacts_from_contact(r["tc"], r["contact"])
    t0 = discard * r["t"][-1]
    late = imp[imp > t0]
    ph = (late * mb.F_DRIVE) % 1.0
    z = np.exp(2j * np.pi * ph)
    s["phase_mean"] = float((np.angle(z.mean()) / (2 * np.pi)) % 1.0) if z.size else np.nan
    s["phase_R"] = float(np.abs(z.mean())) if z.size else np.nan    # 1 = locked
    # contact durations (delta > 0) after the transient
    c = r["contact"].astype(np.int8)
    on = np.flatnonzero(np.diff(c) == 1) + 1
    off = np.flatnonzero(np.diff(c) == -1) + 1
    dur = []
    for a in on:
        b = off[off > a]
        if b.size and r["tc"][a] > t0:
            dur.append(r["tc"][b[0]] - r["tc"][a])
    dur = np.array(dur)
    s["tc_contact_ms"] = float(np.median(dur) * 1e3) if dur.size else np.nan
    s["tc_contact_tau"] = float(np.median(dur) / TAU_CAP) if dur.size else np.nan
    late_rec = r["t"] > t0
    s["Fmax_over_mg"] = float(np.nanmax(r["F"][late_rec]))
    return s


def run_case(geom, t_c, zeta, frac, T, twin=True, bath=None, keep=False, dt=mb.DT):
    """t_c == 0 selects the Molacek-Bush log spring (zeta ignored)."""
    bath = bath or make_bath(geom)
    gam = frac * gamma_F(geom)
    R = bath.fl["R"]
    law = dict(law=1, lawp=mb.mb_lawp()) if t_c == 0 else dict(law=0)
    if t_c == 0:
        t_c = 1e-3          # unused by law 1
    r = mb.simulate(bath, gam, t_c, zeta, T, dt=dt, save_every=int(round(10 * mb.DT / dt)), **law)
    if not np.isfinite(r["y"][-1]):
        return dict(label="blew up"), r
    s = stats(r, R)
    s["Fmax_over_mg"] /= bath.m * mb.G0
    if twin:
        r2 = mb.simulate(bath, gam, t_c, zeta, T, y0=R + mb.H0 + D0, dt=dt,
                         save_every=int(round(10 * mb.DT / dt)), **law)
        n = min(r["y"].size, r2["y"].size)
        tail = slice(int(0.9 * n), n)
        s["d_end"] = float(np.median(np.abs(r["y"][tail] - r2["y"][tail])))
        s["label_twin"] = bounce_stats(r2["t"], r2["y"], r2["e"], r2["tc"],
                                       r2["contact"], R)["label"]
    s.update(geom=geom, t_c=0.0 if law["law"] == 1 else t_c, zeta=zeta, frac=frac,
             gamma=gam, T=T, dt=dt)
    return s, (r if keep else None)


def verdict(s):
    lab = s.get("label", "")
    d = s.get("d_end", np.nan)
    if lab.startswith("("):
        return "periodic" if (not np.isfinite(d) or d < 1e-4) else "periodic?"
    if np.isfinite(d) and d > 1e-4:
        return "chaotic"
    return "irregular"


def grid(name, geoms, settings, fracs, T):
    rows = []
    t0 = time.time()
    for geom in geoms:
        bath = make_bath(geom)
        print(f"# {geom}: {bath.describe()}  Gamma_F = {gamma_F(geom):.4f}", flush=True)
        for (t_c, zeta) in settings:
            for f in fracs:
                s, _ = run_case(geom, t_c, zeta, f, T, bath=bath)
                s["verdict"] = verdict(s)
                rows.append(s)
                print(f"{geom:9s} tc={t_c*1e3:.1f} z={zeta:.2f} G/GF={f:.3f} "
                      f"{s['label']:>8} {s.get('verdict',''):>9} per={s.get('per',0):.3f} "
                      f"f2={s.get('f2',0):.2f} d_end={s.get('d_end',np.nan):.1e} "
                      f"apex={s.get('apex_med',np.nan)*1e4:.0f}um "
                      f"Tc={s.get('tc_contact_ms',np.nan):.2f}ms "
                      f"ph={s.get('phase_mean',np.nan):.2f}/{s.get('phase_R',np.nan):.2f} "
                      f"[{time.time()-t0:.0f}s]", flush=True)
    with open(os.path.join(RES, f"grid_{name}.json"), "w") as fh:
        json.dump(rows, fh, indent=0, default=float)


def ramp(name, geom, t_c, zeta, T_step, fracs_up=None):
    """Stepwise continuation in Gamma, up then down, carrying the full state."""
    bath = make_bath(geom)
    gF = gamma_F(geom)
    fr = np.round(np.arange(0.30, 0.995, 0.01), 3) if fracs_up is None else fracs_up
    rows = []
    for direction, seq in (("up", fr), ("down", fr[::-1])):
        eta = phi = None
        y0, vy0 = None, 0.0
        for f in seq:
            r = mb.simulate(bath, f * gF, t_c, zeta, T_step, y0=y0, vy0=vy0,
                            eta0=eta, phi0=phi)
            # NB: simulate restarts the clock at t = 0, so carry state only at
            # an integer number of drive periods (T_step*80 integer) -> phase
            # of g(t) is continuous.
            s = stats(r, bath.fl["R"])
            s["Fmax_over_mg"] /= bath.m * mb.G0
            s.update(geom=geom, t_c=t_c, zeta=zeta, frac=float(f), dir=direction)
            rows.append(s)
            eta, phi = r["eta"], r["phi"]
            y0, vy0 = r["state"][0], r["state"][1]
            print(f"{direction:4s} {geom} tc={t_c*1e3:.1f} z={zeta:.2f} G/GF={f:.2f} "
                  f"{s['label']:>8} per={s['per']:.3f} f2={s['f2']:.2f} "
                  f"apex={s['apex_med']*1e4:.0f}um", flush=True)
    with open(os.path.join(RES, f"ramp_{name}.json"), "w") as fh:
        json.dump(rows, fh, indent=0, default=float)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "grid":
        name = sys.argv[2]
        geoms = sys.argv[3].split(",")
        settings = [tuple(float(v) for v in p.split(":")) for p in sys.argv[4].split(",")]
        settings = [(a * 1e-3, b) for a, b in settings]
        lo, hi, st = (float(v) for v in sys.argv[5].split(":"))
        fracs = np.round(np.arange(lo, hi + 1e-9, st), 4)
        grid(name, geoms, settings, fracs, float(sys.argv[6]))
    elif cmd == "ramp":
        ramp(sys.argv[2], sys.argv[3], float(sys.argv[4]) * 1e-3, float(sys.argv[5]),
             float(sys.argv[6]))
