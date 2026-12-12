"""
PARAMETER-FREE contact law: the spring/dashpot represents only the DROP's own
deformation (the bath's stiffness and added mass are resolved by the wave
solver), with t_c and zeta taken from the drop's capillary mode-2 oscillation
and its Lamb viscous decay (no tuning):

  2D drop (cylinder, used with the 1D bath, "cylinder law"):
      omega^2 = n(n^2-1) sigma/(rho R^3), n = 2  -> 6 sigma/(rho R^3)   (Rayleigh 1879)
      amplitude decay rate = 2 n (n-1) nu_d / R^2  -> 4 nu_d/R^2          (derived, Lamb's
                                                    dissipation method, see params())
  3D drop (sphere, used with the axisymmetric bath and the F/W channel):
      omega^2 = l(l-1)(l+2) sigma/(rho R^3), l = 2 -> 8 sigma/(rho R^3) (Rayleigh 1879, Lamb s.275)
      amplitude decay rate = (l-1)(2l+1) nu_d/R^2  -> 5 nu_d/R^2         (Lamb 1932 s.355)
  t_c = pi/omega,  zeta = decay/omega,  k = m omega^2,  c = 2 zeta m omega  (FULL mass m,
  not the reduced mass mu = m m_a/(m+m_a) used by flatbath.py / modal_bath.py).

Nothing in HQA.py, flatbath.py, modal_bath.py or sweep.py is modified; they are
imported.

CLI
  python phys.py params
  python phys.py flat LOAD SMODE FRAC [--tc ms] [--z zeta] [--T 10] [--vx0 0.1] [--dxfac 0.5] [--L 24]
        LOAD  cyl | chan       SMODE  R (s = R) | old (s = max(R, 1.5 dx))
  python phys.py pin GEOM FRACLIST [--tc ms] [--z zeta] [--T 20] [--name NAME]
        GEOM  axi | line | linech      (all s = R)
  python phys.py jobs FILE            run every line of FILE (args of 'flat'/'pin')
"""
import argparse
import json
import os
import shlex
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           os.path.join(_ROOT, "experiments", "trapped_walker_experiment"),
           HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import flatbath as fb                                                    # noqa: E402
from HQA import (InitialConditions, ContactModel, PressureKernel,        # noqa: E402
                 stokes_drag_per_length, create_flat_pool)
from damped_bounce import C_DRAG                                         # noqa: E402

RUNS = os.path.join(HERE, "runs")
PINNED = os.path.join(HERE, "pinned")
R = 0.035
RHO_D, SIGMA = 0.949, 20.6
NU_DROP = 0.20            # 20 cSt drop (the bath's 0.16 is the solver's effective value)
W_CH = 1.5 * fb.LAMBDA_F  # channel width for the F/W loading


def params(R=R, rho=RHO_D, sigma=SIGMA, nu_d=NU_DROP):
    tau = np.sqrt(rho * R ** 3 / sigma)
    cyl_w = np.sqrt(6.0) / tau
    sph_w = np.sqrt(8.0) / tau
    cyl_dec = 4.0 * nu_d / R ** 2          # 2 n (n-1) nu/R^2, n = 2
    sph_dec = 5.0 * nu_d / R ** 2          # (l-1)(2l+1) nu/R^2, l = 2
    out = dict(tau_cap=tau, Oh=nu_d * np.sqrt(rho / (sigma * R)),
               cyl=dict(omega=cyl_w, t_c=np.pi / cyl_w, decay=cyl_dec, zeta=cyl_dec / cyl_w,
                        modal_mass_over_m=0.5),
               sph=dict(omega=sph_w, t_c=np.pi / sph_w, decay=sph_dec, zeta=sph_dec / sph_w,
                        modal_mass_over_m=0.3))
    # modal-mass variant: massless spring of stiffness M omega^2 carrying the full mass m
    for key in ("cyl", "sph"):
        q = out[key]["modal_mass_over_m"]
        out[key]["t_c_modal"] = out[key]["t_c"] / np.sqrt(q)
        out[key]["zeta_modal"] = out[key]["zeta"] * np.sqrt(q)
    return out


P = params()
LAW = {"cyl": (P["cyl"]["t_c"], P["cyl"]["zeta"]), "chan": (P["sph"]["t_c"], P["sph"]["zeta"]),
       "axi": (P["sph"]["t_c"], P["sph"]["zeta"]), "line": (P["cyl"]["t_c"], P["cyl"]["zeta"]),
       "linech": (P["sph"]["t_c"], P["sph"]["zeta"])}


# ===================================================================== flat (free drop)

def build_flat(gamma, load, smode, t_c, zeta, vx0, L, dxfac, h0=fb.H0):
    L, N, dx = fb.grid(L, dxfac)
    pool = create_flat_pool(L, fb.H_FLAT)
    phys = fb.physical(gamma)
    s = R if smode == "R" else max(R, 1.5 * dx)
    X = np.arange(-L / 2, L / 2, dx)[:N]
    w0 = np.pi / t_c
    if load == "cyl":
        rho_d = RHO_D
        air = stokes_drag_per_length(R)
    elif load == "chan":
        rho_d = RHO_D * 4.0 * R / (3.0 * W_CH)        # pi R^2 rho_d = m3 / W
        air = 6 * np.pi * 1.81e-4 * R / W_CH
    else:
        raise ValueError(load)
    m = rho_d * np.pi * R ** 2
    ma = PressureKernel(X, L, dx, s).added_mass(pool, phys.rho)
    model = ContactModel(k=m * w0 ** 2, c=2 * zeta * m * w0, mode="real",
                         kernel_sigma=s, air_drag=air)
    wave = fb.FastFlatWave(pool=pool, physical=phys, N=N,
                           init=InitialConditions(np.zeros(N), np.zeros(N)))
    drops = fb.FastDrops(model=model)
    drops.drag_coef = C_DRAG * np.sqrt(fb.FL["rho"] * R / fb.FL["sigma"])
    drops.add_drop(0.0, R + h0, vx0, 0.0, radius=R, density=rho_d)
    drops.bind(wave)
    drops.update_forces(wave)
    return wave, drops, dict(m=m, ma=ma, mu=m, k=model.k, c=model.c, s=s, N=N, dx=dx, L=L)


def flat_name(load, smode, frac, t_c, zeta, vx0, dxfac, L, T):
    return (f"{load}_s{smode}_tc{t_c*1e3:.3f}_z{zeta:.3f}_f{frac:.3f}_vx{vx0:g}"
            f"_dx{dxfac:g}_L{L:g}_T{T:g}.npz")


def run_flat(load, smode, frac, t_c=None, zeta=None, T=10.0, vx0=0.1, dxfac=0.5, L=24.0):
    t_c = LAW[load][0] if t_c is None else t_c
    zeta = LAW[load][1] if zeta is None else zeta
    fn = os.path.join(RUNS, flat_name(load, smode, frac, t_c, zeta, vx0, dxfac, L, T))
    if os.path.exists(fn):
        print("exists", os.path.basename(fn), flush=True)
        return
    gF = fb.gamma_F()                      # 4.196 (flat continuum value; grid independent)
    wave, drops, par = build_flat(frac * gF, load, smode, t_c, zeta, vx0, L, dxfac)
    tag = f"{load} s{smode} tc={t_c*1e3:.2f} z={zeta:.3f} f={frac:.3f}"
    out = fb.integrate(wave, drops, T, fb.DT0, save_every=8, tag=tag)
    os.makedirs(RUNS, exist_ok=True)
    np.savez_compressed(fn, R=R, t_c=t_c, zeta=zeta, frac=frac, gamma=frac * gF, gamma_F=gF,
                        load=load, smode=smode, T=T, vx0=vx0, dt=fb.DT0, drag=True,
                        dxfac=dxfac, eta_final=wave.eta, **par, **out)
    print(f"[{tag}] saved {os.path.basename(fn)} wall {out['wall']:.0f}s", flush=True)


# ===================================================================== pinned (modal bath)

def make_pinned_bath(geom):
    import modal_bath as mb
    if geom == "axi":
        b = mb.ModalBath("axi", 10.0, s=R)
    elif geom in ("line", "linech"):
        b = mb.ModalBath("line", 20.0, s=R)
        if geom == "linech":
            b.m = RHO_D * (4.0 / 3.0) * np.pi * R ** 3 / W_CH
            b.drag = 6 * np.pi * mb.MU_AIR * R / W_CH
    else:
        raise ValueError(geom)
    b.mu = b.m                     # physical law: k = m omega^2, c = 2 zeta m omega
    return b


def run_pinned(geom, fracs, t_c=None, zeta=None, T=20.0, name=None):
    import sweep as csw
    t_c = LAW[geom][0] if t_c is None else t_c
    zeta = LAW[geom][1] if zeta is None else zeta
    name = name or f"{geom}_tc{t_c*1e3:.3f}_z{zeta:.3f}"
    fn = os.path.join(PINNED, f"{name}.json")
    rows = json.load(open(fn)) if os.path.exists(fn) else []
    done = {round(r["frac"], 4) for r in rows}
    bath = make_pinned_bath(geom)
    sgeom = "axi_sR" if geom == "axi" else "line_sR"
    print(f"# {geom}: m={bath.m:.4e} m_a={bath.ma:.4e} k={bath.contact(t_c, zeta)} "
          f"GammaF={csw.gamma_F(sgeom):.4f}", flush=True)
    t0 = time.time()
    for f in fracs:
        if round(f, 4) in done:
            continue
        s, _ = csw.run_case(sgeom, t_c, zeta, f, T, bath=bath)
        s["verdict"] = csw.verdict(s)
        s["geom"] = geom
        rows.append(s)
        print(f"{geom:6s} tc={t_c*1e3:.2f} z={zeta:.3f} G/GF={f:.3f} {s['label']:>8} "
              f"{s.get('verdict',''):>9} per={s.get('per',0):.3f} d_end={s.get('d_end',np.nan):.1e} "
              f"Tc={s.get('tc_contact_ms',np.nan):.2f}ms ph={s.get('phase_mean',np.nan):.2f}/"
              f"{s.get('phase_R',np.nan):.2f} [{time.time()-t0:.0f}s]", flush=True)
        os.makedirs(PINNED, exist_ok=True)
        with open(fn, "w") as fh:
            json.dump(rows, fh, indent=0, default=float)


# ===================================================================== CLI

def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--tc", type=float)
    ap.add_argument("--z", type=float)
    ap.add_argument("--T", type=float)
    ap.add_argument("--vx0", type=float, default=0.1)
    ap.add_argument("--dxfac", type=float, default=0.5)
    ap.add_argument("--L", type=float, default=24.0)
    ap.add_argument("--name")
    a = ap.parse_args(argv)
    tc = None if a.tc is None else a.tc * 1e-3
    if a.cmd == "params":
        print(json.dumps(P, indent=1, default=float))
        with open(os.path.join(HERE, "params.json"), "w") as fh:
            json.dump(P, fh, indent=1, default=float)
    elif a.cmd == "flat":
        load, smode, frac = a.args[0], a.args[1], float(a.args[2])
        run_flat(load, smode, frac, tc, a.z, a.T or 10.0, a.vx0, a.dxfac, a.L)
    elif a.cmd == "pin":
        geom = a.args[0]
        fr = [float(v) for v in a.args[1].split(",")]
        run_pinned(geom, fr, tc, a.z, a.T or 20.0, a.name)
    elif a.cmd == "jobs":
        for line in open(a.args[0]):
            line = line.strip()
            if line and not line.startswith("#"):
                main(shlex.split(line))
    else:
        raise SystemExit(a.cmd)


if __name__ == "__main__":
    main(sys.argv[1:])
