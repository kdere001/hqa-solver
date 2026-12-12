"""
Direct simulation of Nachbin's PRESCRIBED-bounce droplet on a FLAT periodic
HQA bath, to validate the semi-analytic Gam_W and u(Gam).

Wave solver: flatbath.FastFlatWave (HQA.WaveSimulation with cached real-FFT
multipliers; same Stormer-Verlet kick/drift, same 2 nu d_xx terms, verified
equal to HQA by flatbath.py --selftest).  Drop: prescribed_bounce.py's model,

    m X'' + c F(t) X' = -F(t) S(t),   F(t) = F_amp sin(pi tau/Tc), tau = t - t_on mod T_F,
    m = 4/3 pi R^3 rho, c = 0.01 s/cm, Tc = T_F/4,

with the wave loaded by a line load q(t) = lam F(t) (lam = 2/(pi R): Nachbin's
P = F/(pi R^2) on |x-X|<R; lam = 1/W: channel F/W) through the footprint g:

  --foot spec   (default) g_hat(k) = sinc(kR) applied spectrally on the box
                modes: exactly the theory's footprint, continuous in X.
  --foot cells  prescribed_bounce.tophat_cells-style exact cell integration
                (the repo discretisation; read = normalised cell average).

Time stepping copied from prescribed_bounce.run (drag explicit in the opening
half-kick, implicit in the closing one; F from the step index).
Grid: L = 24, N = 768, dx = 0.03125, dt = 3.125e-5 (800 steps per T_F).

Usage: python sim_prescribed.py FRAC [--phi 0] [--lam N|W] [--T 20] [--v0 0.3]
        -> sim_<tag>.npz
"""
import argparse
import os
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np                                                       # noqa: E402
from numpy.fft import rfft, irfft, rfftfreq                              # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           os.path.join(_ROOT, "experiments", "contact_parameters_experiment"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from HQA import PhysicalParams, InitialConditions, create_flat_pool     # noqa: E402
from flatbath import FastFlatWave                                         # noqa: E402
import wtheory as W                                                       # noqa: E402

R, RHO = W.R, W.RHO
M3 = 4.0 / 3.0 * np.pi * R ** 3 * RHO
C_DRAG = 0.01
L, N = 24.0, 768
DX = L / N
DT = 3.125e-5
STEPS_F = 800
STEPS_C = 200
F_AMP = np.pi * M3 * W.G0 * W.TF / (2 * (W.T / 2))   # impulse m g T_F over Tc = T/2 (= 2 pi m g)
LAM = {"N": 2.0 / (np.pi * R), "W": 1.0 / (1.5 * W.LAMBDA_F)}


def physical(gamma):
    return PhysicalParams(sigma=W.SIG, rho=RHO, nu=W.NU, g0=W.G0, gamma=gamma,
                          Omega=W.OM)


def run(frac, phi=0.0, lam="N", T=20.0, v0=0.3, foot="spec", gamma_F=W.GAMMA_F,
        tag=None):
    gamma = frac * gamma_F
    pool = create_flat_pool(L, W.H)
    X = np.arange(-L / 2, L / 2, DX)[:N]
    x0 = X[0]
    wave = FastFlatWave(pool=pool, physical=physical(gamma), N=N,
                        init=InitialConditions(np.zeros(N), np.zeros(N)))
    k = 2 * np.pi * rfftfreq(N, d=DX)
    gh = np.sinc(k * R / np.pi)
    gh[0] = 0.0
    gh[-1] = 0.0                                   # Nyquist dropped
    lamv = LAM[lam]
    i_on = int(round((phi % (2 * np.pi)) / W.OM / DT)) % STEPS_F

    def Fof(i):
        s = (i - i_on) % STEPS_F
        return F_AMP * np.sin(np.pi * s * DT / (W.T / 2)) if s < STEPS_C else 0.0

    def cells(xd):
        r = X - xd
        r = r - L * np.round(r / L)
        lo = np.maximum(r - DX / 2, -R)
        hi = np.minimum(r + DX / 2, R)
        return np.clip(hi - lo, 0.0, None) / DX

    def forces(i, xd):
        F = Fof(i)
        if foot == "spec":
            ph = np.exp(1j * k * (xd - x0))
            S = (2.0 / N) * float(np.real(np.sum(1j * k * gh * rfft(wave.eta) * ph)))
            if F == 0.0:
                return F, S, None
            P = irfft((N / L) * lamv * F * gh * np.conj(ph), n=N)
            return F, S, P
        w = cells(xd)
        ex = wave.eta_x()
        S = float(w @ ex) / w.sum()
        if F == 0.0:
            return F, S, None
        P = lamv * F / (2 * R) * w
        return F, S, P - P.mean()

    x, v = 0.0, v0
    n = int(round(T / DT))
    xs, vs, ts = [], [], []
    F, S, P = forces(0, x)
    t0 = time.time()
    hd = DT / 2
    for i in range(n):
        wave.kick(hd, P)
        v = v + hd * (-F * S / M3 - C_DRAG * F * v / M3)
        wave.drift(DT)
        x = x + DT * v
        F, S, P = forces(i + 1, x)
        wave.kick(hd, P)
        v = (v + hd * (-F * S / M3)) / (1 + hd * C_DRAG * F / M3)
        if (i + 1) % STEPS_F == 0:
            ts.append((i + 1) * DT)
            xs.append(x)
            vs.append(v)
        if (i + 1) % int(round(2.0 / DT)) == 0:
            print(f"[{frac:.3f} {lam} phi={phi:.2f}] t={(i + 1) * DT:5.1f} x={x:+8.3f} "
                  f"v={v:+.3f} wall={time.time() - t0:.0f}s", flush=True)
            if not np.isfinite(x):
                break
    ts, xs, vs = map(np.array, (ts, xs, vs))
    late = ts > 0.75 * ts[-1]
    u = (xs[late][-1] - xs[late][0]) / (ts[late][-1] - ts[late][0])
    tag = tag or f"sim_{lam}_phi{phi:.2f}_f{frac:.3f}_v{v0:g}_{foot}"
    np.savez(os.path.join(_HERE, tag + ".npz"), frac=frac, gamma=gamma, phi=phi,
             lam=lam, lamv=lamv, T=T, v0=v0, foot=foot, t=ts, x=xs, v=vs, u=u,
             eta_final=wave.eta, wall=time.time() - t0)
    print(f"[{tag}] u_late = {u:+.4f} cm/s   wall {time.time() - t0:.0f}s", flush=True)
    return u


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fracs", type=float, nargs="+")
    ap.add_argument("--phi", type=float, default=0.0)
    ap.add_argument("--lam", default="N")
    ap.add_argument("--T", type=float, default=20.0)
    ap.add_argument("--v0", type=float, default=0.3)
    ap.add_argument("--foot", default="spec")
    a = ap.parse_args()
    for fr in a.fracs:
        run(fr, a.phi, a.lam, a.T, a.v0, a.foot)
