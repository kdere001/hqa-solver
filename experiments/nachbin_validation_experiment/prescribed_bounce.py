"""
Nachbin's PRESCRIBED-BOUNCE droplet on the Galerkin variable-bottom pool: do
two droplets stay trapped in their side cavities?

WHY THIS FILE EXISTS
--------------------
With our free-bouncing contact model (linear spring, mode "real"), two droplets
released at the side-cavity floors bounce chaotically (0.2-0.36 impacts per
drive period, mm-to-cm flights) and leave their cavities 35-93% of the time,
with water-like and with silicone-oil constants alike (silicone_trapping.py).
Nachbin's models on essentially the same pool keep both droplets trapped.  The
difference that is left is the droplet model itself, so this file swaps ours
for theirs and keeps everything else (Galerkin mapped pool, wave solver,
silicone constants, the measured gamma_F = 5.4199).

THE MODEL (Nachbin, Milewski & Bush, PRF 2, 034801, 2017;
           Correa-Neto & Nachbin, Comput. Appl. Math. 45:234, 2026)
No vertical dynamics.  Each droplet j moves only horizontally,

    m X_j'' + c F(t) X_j' = -F(t) eta_x(X_j, t),

and presses on the bath through the Bernoulli equation,

    phi_t = ... - (1/rho) sum_j P_d(x - X_j),
    P_d   = F(t) / (pi R^2)   on |x - X_j| < R,   0 elsewhere,

with a prescribed contact force, once per Faraday period T_F = 4 pi / w0,

    F(t) = (2 pi^2 m g / (w0 Tc)) sin(pi tau / Tc),   0 <= tau < Tc = T_F/4,
    tau  = t mod T_F,                                  F = 0 otherwise.

Its impulse over one contact is m g T_F (weight balanced over a period); this
is checked numerically in `checks()`.  m = (4/3) pi R^3 rho is the 3D mass, as
in Nachbin.  The bath frame gravity is HQA's g0 (1 + gamma sin(Omega t)), i.e.
exactly g (1 + Gamma sin(w0 t)) with Omega = w0 = 2 pi 80; contact starts at
t = n T_F (tau = 0), so it spans w0 t in [0, pi] mod 4 pi, the half drive
period in which the effective gravity exceeds g.

DISCRETISATION CHOICES (the grid is dx = 0.03125 < 2R = 0.07)
  * Top-hat -> grid: integrated EXACTLY onto grid cells.  Cell i gets
    P0 * |cell_i  intersect  [X-R, X+R]| / dx, so dx * sum P = P0 * 2R exactly
    and the field moves continuously with X (2-4 partially covered cells).
  * Slope read: the same cell weights, normalised, average the spectral eta_x
    over the footprint -- the discrete adjoint of the spread, = (eta(X+R) -
    eta(X-R)) / 2R in the continuum.  The attenuation against a point value is
    sinc(k_F R) ~ 0.96.  The "point" read instead evaluates the Fourier series
    of eta_x exactly at X (Nachbin's pointwise read); case two44pt uses it.
  * The domain mean of P is removed before the kick.  A uniform pressure only
    shifts phi by a function of time (a gauge), but here it would grow the
    phi mean linearly, and the Galerkin DtoN annihilates constants only to
    ~2e-6, so it would leak into eta.  Removing it changes no physics.
  * Time stepping: Stormer-Verlet, interleaved as in silicone_trapping.py:
    wave kick + droplet half-kick at t, wave drift + droplet drift, slope and
    pressure at t+dt, closing kicks.  The drag c F X' is explicit in the
    opening half-kick and implicit in the closing one (symmetric, and
    unconditionally stable for the linear drag).  F is evaluated from the step
    index, so contact windows are exactly 200 of every 800 steps.

Constants: R = 0.035, rho = 0.949, sigma = 20.6, nu = 0.16, g = 981, 80 Hz,
c = 0.01 s/cm (Nachbin's drag).

Run (separate processes, at most four at a time):
    export OPENBLAS_NUM_THREADS=1
    P=experiments/nachbin_validation_experiment/prescribed_bounce.py
    python $P --checks
    for c in nodrop092 single44 single47 single52; do python $P --case $c & done; wait
    for c in two44 two080 two086 two092; do python $P --case $c & done; wait
    # diagnostics: point slope read, free walking on a flat pool, a resolved
    # footprint (_a2), weaker wave-making (_p025, _p010), fixed-droplet forces
    for c in two44pt flat080 flat090 single44_a2; do python $P --case $c & done; wait
    for c in two44_a2 two080_a2 two086_a2 two092_a2; do python $P --case $c & done; wait
    for c in two44_p025 two44_p010; do python $P --case $c & done
    python $P --landscape 0.035 & python $P --landscape 0.0625 & wait
    python $P --report --plot
Outputs: prescribed_<case>.npz, prescribed_landscape_*.npy,
         prescribed_trajectories.png.  Results: RESULTS_prescribed.md
"""
import argparse
import json
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                       # noqa: E402
from numpy.fft import fft, fftfreq                                       # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from HQA import (PhysicalParams, InitialConditions, WaveSimulation,       # noqa: E402
                 spectral_derivative, faraday_wavenumber, create_flat_pool)
from geometry import build_pool, cavity_centres, X, L, N, DX, DT            # noqa: E402

# ------------------------------------------------------------ constants --
R, RHO, SIGMA, NU, G0 = 0.035, 0.949, 20.6, 0.16, 981.0
F_DRIVE = 80.0
W0 = 2 * np.pi * F_DRIVE            # drive angular frequency
T_F = 4 * np.pi / W0                # Faraday period, 1/40 s
T_C = T_F / 4                       # contact time
C_DRAG = 0.01                       # s/cm
M_DROP = 4.0 / 3.0 * np.pi * R ** 3 * RHO
F_AMP = 2 * np.pi ** 2 * M_DROP * G0 / (W0 * T_C)
P_AREA = np.pi * R ** 2

STEPS_F = int(round(T_F / DT))      # 800
STEPS_C = int(round(T_C / DT))      # 200
assert abs(STEPS_F * DT - T_F) < 1e-12 and abs(STEPS_C * DT - T_C) < 1e-12

SIDE = (0.9, 2.1)                   # drawn side-cavity walls, |x|
OFFSET = 0.02                       # right droplet offset (mirror breaking)

with open(os.path.join(_HERE, "silicone_thresholds.json")) as _f:
    GAMMA_F = json.load(_f)["gamma_F"]          # 5.4199

# name -> (number of droplets, gamma, slope read, T)
CASES = {
    "nodrop092": (0, 0.92 * GAMMA_F, "tophat", 4.0),
    "single44": (1, 4.4, "tophat", 10.0),
    "single47": (1, 4.7, "tophat", 10.0),
    "single52": (1, 5.2, "tophat", 10.0),
    "two44": (2, 4.4, "tophat", 10.0),
    "two080": (2, 0.80 * GAMMA_F, "tophat", 10.0),
    "two086": (2, 0.86 * GAMMA_F, "tophat", 10.0),
    "two092": (2, 0.92 * GAMMA_F, "tophat", 10.0),
    "two44pt": (2, 4.4, "point", 10.0),
    # diagnostic: free walking on a FLAT pool of the cavity depth (droplet at
    # x = 0.02, kicked with vx = 0.2 cm/s since a flat periodic pool is
    # translation invariant and gives no seed); gamma as a fraction of that
    # pool's own threshold
    "flat080": (1, 0.80 * 4.5401, "tophat", 5.0),
    "flat090": (1, 0.90 * 4.5401, "tophat", 5.0),
    # sensitivity (NOT Nachbin's model): wave-making pressure scaled down
    "two44_p025": (2, 4.4, "tophat", 10.0),
    "two44_p010": (2, 4.4, "tophat", 10.0),
}
PSCALE = {"two44_p025": 0.25, "two44_p010": 0.10}
# resolved footprint: top-hat half-width 2*DX = 0.0625 instead of R (same
# total load, pressure P0*R/a); the slope is read over the same footprint
A2 = 2 * DX
for _n in ("single44", "two44", "two080", "two086", "two092"):
    CASES[_n + "_a2"] = CASES[_n]
FOOT = {n: A2 for n in CASES if n.endswith("_a2")}
GAMMA_F_FLAT = 4.5401               # flat H = 0.42, HQA.faraday_threshold
H_FLAT = 0.42
TWO = ["two44", "two080", "two086", "two092", "two44pt", "two44_p025",
       "two44_p010", "two44_a2", "two080_a2", "two086_a2", "two092_a2"]
SINGLE = ["single44", "single47", "single52", "single44_a2"]
FLAT = ["flat080", "flat090"]

KX = 2 * np.pi * fftfreq(N, d=DX)
KX_NYQ0 = KX.copy()
KX_NYQ0[N // 2] = 0.0               # derivative of the Nyquist mode dropped


def contact_force(i):
    """F at step i (time i*DT), from the step index so windows are exact."""
    tau = (i % STEPS_F) * DT
    if (i % STEPS_F) < STEPS_C:
        return F_AMP * np.sin(np.pi * tau / T_C)
    return 0.0


def tophat_cells(x_d, a=R):
    """Fraction of each grid cell covered by [x_d - a, x_d + a] (periodic).
    dx * sum = 2a exactly."""
    r = X - x_d
    r = r - L * np.round(r / L)
    lo = np.maximum(r - DX / 2, -a)
    hi = np.minimum(r + DX / 2, a)
    return np.clip(hi - lo, 0.0, None) / DX


def slope_at(eta, x_d, mode, eta_x=None, a=R):
    if mode == "tophat":
        w = tophat_cells(x_d, a)
        return float(w @ eta_x) / w.sum()
    # exact Fourier interpolation of eta_x at x_d
    c = fft(eta) / N
    return float(np.real(np.sum(1j * KX_NYQ0 * c * np.exp(1j * KX * (x_d - X[0])))))


def physical(gamma):
    return PhysicalParams(sigma=SIGMA, rho=RHO, nu=NU, g0=G0, gamma=gamma, Omega=W0)


# =============================================================== checks

def checks():
    imp = sum(contact_force(i) for i in range(STEPS_F)) * DT     # left Riemann
    exact = M_DROP * G0 * T_F
    print(f"m = {M_DROP:.4e} g   F_amp = {F_AMP:.4e} dyn   peak P = "
          f"{F_AMP / P_AREA:.1f} dyn/cm^2")
    print(f"impulse per Faraday period: sum F dt = {imp:.6e}   m g T_F = "
          f"{exact:.6e}   rel. err {imp / exact - 1:+.2e}")
    for xd in (1.4375, 1.4575, 1.0, -3.99):
        w = tophat_cells(xd)
        print(f"top-hat at x = {xd:+.4f}: dx*sum w = {DX * w.sum():.6f} (2R = "
              f"{2 * R:.3f}), cells touched = {int((w > 0).sum())}")
    eta = 1e-3 * np.sin(2 * np.pi * 3 * X / L)
    exact_s = 1e-3 * (2 * np.pi * 3 / L) * np.cos(2 * np.pi * 3 * 1.3 / L)
    ex = spectral_derivative(eta, L)
    print(f"slope read, smooth test field: point {slope_at(eta, 1.3, 'point'):.6e}"
          f"  tophat {slope_at(eta, 1.3, 'tophat', ex):.6e}  exact {exact_s:.6e}")
    pool, h = build_pool()
    m = (X >= 0.7) & (X <= 2.1)
    k = faraday_wavenumber(physical(0.0), float(h[m].max()))
    print(f"k_F = {k:.3f} /cm, lambda_F = {2 * np.pi / k:.3f} cm, "
          f"sinc(k_F R) = {np.sin(k * R) / (k * R):.4f}")
    print(f"g_of_t convention: g0*(1+gamma*sin(Omega t)), Omega = {W0:.3f}; "
          f"contact window w0 t in [0, pi] mod 4 pi")
    print(f"gamma_F = {GAMMA_F:.4f}; 0.80/0.86/0.92 -> "
          f"{0.8 * GAMMA_F:.4f} {0.86 * GAMMA_F:.4f} {0.92 * GAMMA_F:.4f}")


# ================================================================== run

def run(name, save_every=20):
    nd, gamma, slope_mode, T = CASES[name]
    pscale = PSCALE.get(name, 1.0)
    a = FOOT.get(name, R)
    pool, h = build_pool()
    xl, xr = cavity_centres(h)
    x0 = {0: [], 1: [xr + OFFSET], 2: [xl, xr + OFFSET]}[nd]
    if name in FLAT:
        pool, h, x0 = create_flat_pool(L, H_FLAT), np.full(N, H_FLAT), [OFFSET]
    rng = np.random.default_rng(0)
    eta0 = 1e-5 * rng.standard_normal(N) if nd == 0 else np.zeros(N)
    wave = WaveSimulation(pool=pool, physical=physical(gamma), N=N,
                          init=InitialConditions(eta0, np.zeros(N)))
    x = np.array(x0, float)
    v = np.zeros(nd)
    if name in FLAT:
        v[:] = 0.2
    n = int(round(T / DT))
    nrec = n // save_every + 1
    t_rec = np.full(nrec, np.nan)
    x_rec = np.full((nrec, max(nd, 1)), np.nan)
    v_rec = np.full((nrec, max(nd, 1)), np.nan)
    s_rec = np.full((nrec, max(nd, 1)), np.nan)
    eta_max = np.full(nrec, np.nan)
    eta_snap, t_snap = [], []

    def forces(i):
        """Slopes and pressure field at step i (state at time i*DT)."""
        F = contact_force(i)
        ex = spectral_derivative(wave.eta, L) if slope_mode == "tophat" else None
        s = np.array([slope_at(wave.eta, xd, slope_mode, ex, a) for xd in x])
        if F == 0.0 or nd == 0:
            return F, s, None
        P = np.zeros(N)
        for xd in x:
            P += pscale * (F / P_AREA) * (R / a) * tophat_cells(xd, a)
        return F, s, P - P.mean()

    F, s, P = forces(0)
    blew = None
    j = 0
    gF = GAMMA_F_FLAT if name in FLAT else GAMMA_F
    print(f"[{name}] nd = {nd}  gamma = {gamma:.4f} = {gamma / gF:.3f} gamma_F"
          f"  slope = {slope_mode}  a = {a}  pscale = {pscale}  T = {T}", flush=True)
    for i in range(n):
        if i % save_every == 0:
            t_rec[j] = i * DT
            x_rec[j, :nd], v_rec[j, :nd], s_rec[j, :nd] = x, v, s
            eta_max[j] = float(np.abs(wave.eta).max())
            j += 1
        if i % STEPS_F == 0 and (i // STEPS_F) % 20 == 0:
            eta_snap.append(wave.eta.copy())
            t_snap.append(i * DT)
        hd = DT / 2
        # opening half-kicks at t_i
        wave.kick(hd, P)
        v = v + hd * (-F * s / M_DROP - C_DRAG * F * v / M_DROP)
        # drifts to t_{i+1}
        wave.drift(DT)
        x = x + DT * v
        x = (x + L / 2) % L - L / 2
        # forces at t_{i+1}, closing half-kicks
        F, s, P = forces(i + 1)
        wave.kick(hd, P)
        v = (v + hd * (-F * s / M_DROP)) / (1 + hd * C_DRAG * F / M_DROP)
        if not np.isfinite(wave.eta).all() or not np.isfinite(x).all():
            blew = (i + 1) * DT
            print(f"[{name}] BLEW UP at t = {blew:.4f}", flush=True)
            break
        if (i + 1) % int(round(1.0 / DT)) == 0:
            print(f"[{name}] t = {(i + 1) * DT:5.2f}  x = {np.round(x, 4)}  "
                  f"eta_max = {np.abs(wave.eta).max():.3e}", flush=True)
    np.savez_compressed(
        os.path.join(_HERE, f"prescribed_{name}.npz"),
        nd=nd, gamma=gamma, gamma_F=GAMMA_F, pscale=pscale, foot=a, slope_mode=slope_mode, T=T,
        R=R, c=C_DRAG, blew_up=np.nan if blew is None else blew,
        t=t_rec[:j], x=x_rec[:j], vx=v_rec[:j], slope=s_rec[:j],
        eta_max=eta_max[:j], eta_snap=np.array(eta_snap), t_snap=np.array(t_snap),
        eta_final=wave.eta, X=X, h=h)
    print(f"[{name}] done", flush=True)


# ===================================================== force landscape

def landscape(a, gamma=4.4, T=1.0, xs=None):
    """
    Droplet HELD FIXED at each x (bouncing in place, no horizontal motion) on
    the Galerkin pool, from a flat bath; returns the contact-averaged slope
    <F eta_x>/<F> over the last 10 Faraday periods.  -<...>/c is the speed it
    would drift at.  `a` is the footprint half-width: R is the model, 2*DX a
    resolvable footprint (same total load, so the pressure is P0 * R/a).
    """
    if xs is None:
        xs = np.round(np.arange(0.95, 2.051, 0.1), 3)
    pool, _ = build_pool()
    out = []
    n = int(round(T / DT))
    for xd in xs:
        wave = WaveSimulation(pool=pool, physical=physical(gamma), N=N,
                              init=InitialConditions(np.zeros(N), np.zeros(N)))
        w = tophat_cells(xd, a)
        wn = w / w.sum()

        def P_of(i):
            F = contact_force(i)
            if F == 0.0:
                return F, None
            P = (F / P_AREA) * (R / a) * w
            return F, P - P.mean()

        acc_fs = acc_f = 0.0
        F, P = P_of(0)
        for i in range(n):
            wave.kick(DT / 2, P)
            wave.drift(DT)
            F, P = P_of(i + 1)
            wave.kick(DT / 2, P)
            if i + 1 >= n - 10 * STEPS_F and F > 0:
                acc_fs += F * float(wn @ spectral_derivative(wave.eta, L))
                acc_f += F
        out.append((float(xd), acc_fs / acc_f, float(np.abs(wave.eta).max())))
        print(f"[landscape a={a:.4f}] x = {xd:+.3f}  <F eta_x>/<F> = "
              f"{acc_fs / acc_f:+.3e}  drift v = {-acc_fs / acc_f / C_DRAG:+.2f} cm/s",
              flush=True)
    tag = "R" if a == R else f"{a:.4f}"
    np.save(os.path.join(_HERE, f"prescribed_landscape_{tag}.npy"), np.array(out))
    return out


# =============================================================== report

def _load(name):
    p = os.path.join(_HERE, f"prescribed_{name}.npz")
    return np.load(p) if os.path.exists(p) else None


def census(names):
    rows = []
    for name in names:
        r = _load(name)
        if r is None:
            continue
        nd = int(r["nd"])
        t, x, vx = r["t"], r["x"], r["vx"]
        blew = float(r["blew_up"])
        if nd == 0:
            em = r["eta_max"]
            rows.append(dict(case=name, gamma=float(r["gamma"]), drop="-",
                             eta_start=em[:len(em) // 10].max(),
                             eta_end=em[-len(em) // 10:].max(), blew=blew))
            continue
        late = t >= 0.5 * t[-1]
        for k in range(nd):
            xk = x[:, k]
            own = xk > 0 if (nd == 1 or k == 1) else xk < 0
            a = np.abs(xk)
            inside = own & (a > SIDE[0]) & (a < SIDE[1])
            rows.append(dict(
                case=name, gamma=float(r["gamma"]),
                frac=float(r["gamma"]) / (GAMMA_F_FLAT if name in FLAT else GAMMA_F),
                drop="R" if (nd == 1 or k == 1) else "L",
                outside=1 - inside.mean(), xmin=xk.min(), xmax=xk.max(),
                osc=np.ptp(xk[late]), rms_v=np.sqrt(np.mean(vx[:, k] ** 2)),
                rms_v_late=np.sqrt(np.mean(vx[late, k] ** 2)),
                mean=xk.mean(), mean_late=xk[late].mean(),
                eta_max=r["eta_max"].max(), blew=blew, T=float(t[-1])))
    return rows


def report():
    rows = census(["nodrop092"])
    for r in rows:
        print(f"no droplet, gamma = {r['gamma']:.4f}: eta_max first 10% "
              f"{r['eta_start']:.2e}, last 10% {r['eta_end']:.2e}, "
              f"blew up: {'no' if not np.isfinite(r['blew']) else r['blew']}")
    hdr = (f"{'case':>9} {'gamma':>6} {'G/GF':>5} {'drop':>4} {'outside':>8} "
           f"{'x range':>17} {'osc 2nd half':>12} {'rms vx':>7} {'rms vx 2h':>9} "
           f"{'mean x':>8} {'mean 2h':>8} {'eta max':>8} {'blew':>5}")
    print(hdr)
    for r in census(SINGLE + TWO + FLAT):
        print(f"{r['case']:>9} {r['gamma']:6.3f} {r['frac']:5.2f} {r['drop']:>4} "
              f"{r['outside']:8.1%} {r['xmin']:+8.3f}..{r['xmax']:+7.3f} "
              f"{r['osc']:12.3f} {r['rms_v']:7.3f} {r['rms_v_late']:9.3f} "
              f"{r['mean']:+8.3f} {r['mean_late']:+8.3f} {r['eta_max']:8.4f} "
              f"{'no' if not np.isfinite(r['blew']) else round(r['blew'], 3):>5}")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in SINGLE + TWO if _load(n) is not None]
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 1.9 * len(names)),
                             sharex=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        r = _load(name)
        for lo, hi in ((-SIDE[1], -SIDE[0]), SIDE):
            ax.axhspan(lo, hi, color="0.9", zorder=0)
        ax.axhspan(-0.5, 0.5, color="0.95", zorder=0)
        for k in range(int(r["nd"])):
            ax.plot(r["t"], r["x"][:, k], lw=0.6,
                    color=("C3" if k == int(r["nd"]) - 1 else "C0"))
        ax.set_ylim(-2.4, 2.4)
        ax.set_ylabel("x (cm)")
        g = float(r["gamma"])
        ax.set_title(f"{name}: $\\Gamma$ = {g:.3f} = {g / GAMMA_F:.2f} "
                     f"$\\Gamma_F$, slope read: {r['slope_mode']}", fontsize=9)
    axes[-1].set_xlabel("t (s)")
    fig.tight_layout()
    out = os.path.join(_HERE, "prescribed_trajectories.png")
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", action="store_true")
    ap.add_argument("--case", choices=list(CASES))
    ap.add_argument("--landscape", type=float, default=None,
                    help="footprint half-width a (cm); e.g. 0.035 or 0.0625")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.checks:
        checks()
    if a.case:
        run(a.case)
    if a.landscape is not None:
        landscape(R if abs(a.landscape - R) < 1e-9 else a.landscape)
    if a.report:
        report()
    if a.plot:
        plot()
