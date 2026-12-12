"""
Which contact mode is more physical: "ghost" or "real"?

The arbiter is CONSERVATION LAWS, because they are constraints the model must
obey regardless of how it is built -- unlike the variational argument, which is
a statement about the model's own structure.

Two independent laws, on a flat periodic pool, inviscid and unshaken, where both
hold EXACTLY so any drift is the contact model's:

  energy    E = E_wave + E_droplet + E_spring
  momentum  P = P_fluid + P_droplet        (conserved by translation invariance)

The momentum prediction, worked out from the exchange: a surface pressure P on a
surface of slope eta_x pushes the fluid horizontally at +F_N*R[eta_x], and the
reaction on the droplet is -F_N*slope_read.  These cancel IFF slope_read is read
from the same field the pressure acts on:

    mode     droplet feels          fluid feels            sum
    real     -F_N*R_real[eta_x]     +F_N*R_real[eta_x]     0
    ghost    -F_N*R_ghost[eta_x]    +F_N*R_real[eta_x]     != 0

So ghost is predicted to fail momentum, and that prediction is what T2 tests.

This file measures.  It writes `conservation.npz` and plots nothing -- the
figures are built from that file by `plot_conservation.py`, so a re-plot does
not mean a 4-minute re-run.

Run:  python experiments/ghost_method_experiment/conservation.py --t0    # validate only
      python experiments/ghost_method_experiment/conservation.py --all   # ~4 min
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repo root

from HQA import (PhysicalParams, InitialConditions, WaveSimulation,
                    DropSystem, ContactModel, PressureKernel, Simulation,
                    ComputationalParams, create_flat_pool, spectral_derivative,
                    make_traveling_IC_flat)

# Same geometry as test_droplet.py, so numbers are comparable with the README.
L, H, N = 6.0, 0.5, 256
DX, DT = L / N, 1e-3 * (L / N)
R, RHO_D = 0.04, 0.95
M = RHO_D * np.pi * R ** 2
X = np.arange(-L / 2, L / 2, DX)

MODES = ("real", "ghost")
PASS = []


def check(name, ok, detail=""):
    PASS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")


# ======================================================== the new diagnostic =

def fluid_momentum(wave):
    """
    Horizontal momentum of the fluid, per unit transverse length (g/s).

        P_fluid = rho * integral( eta * phi_x ) dx

    This is the generator of x-translations for the Zakharov pair (eta, rho*phi):
    with P as Hamiltonian, eta_t = dP/d(psi) and psi_t = -dP/d(eta) reproduce a
    rigid shift.  The SIGN is fixed by requiring the droplet/fluid exchange to
    cancel in "real" mode, and is cross-checked in T0 against a rightward
    travelling wave (which must carry positive momentum).
    """
    phi_x = spectral_derivative(wave.phi, wave.pool.L)
    return wave.physical.rho * wave.dx * float(wave.eta @ phi_x)


def drop_momentum(drops):
    return float(sum(d.mass * d.vx for d in drops.drops))


def total_momentum(sim):
    return fluid_momentum(sim.wave) + drop_momentum(sim.drops)


def total_energy(sim):
    g = sim.wave.g_of_t()
    return sim.wave.energy()["total"] + sim.drops.energy(g)["total"]


# ================================================================== harness ==

def build(mode="real", t_c=3e-3, eta0=None, phi0=None, y0=None,
          vy0=0.0, x0=0.0, vx0=0.0, sigma=None, nu=0.0, gamma=0.0):
    """Flat pool, inviscid and unshaken by default.  Returns (wave, drops, m_a).

    Mirrors test_droplet.build but is defined locally: test_droplet.py has no
    __main__ guard, so importing it would execute its whole 19-check suite.
    """
    pool = create_flat_pool(L, H)
    phys = PhysicalParams(sigma=70.0, rho=1.0, nu=nu, g0=981.0,
                          gamma=gamma, Omega=2 * np.pi * 80)
    IC = InitialConditions(np.zeros(N) if eta0 is None else eta0.copy(),
                           np.zeros(N) if phi0 is None else phi0.copy())
    wave = WaveSimulation(pool=pool, physical=phys, N=N, init=IC)
    s = max(R, 1.5 * DX) if sigma is None else sigma
    m_a = PressureKernel(X, L, DX, s).added_mass(pool, phys.rho)
    drops = DropSystem(model=ContactModel.from_contact_time(
        t_c, M, m_a, mode=mode, kernel_sigma=sigma))
    drops.add_drop(x0, R + 0.02 if y0 is None else y0, vx0, vy0,
                   radius=R, density=RHO_D)
    drops.bind(wave)
    return wave, drops, m_a


def run(wave, drops, n, collect=None, dt_factor=1e-3):
    comp = ComputationalParams(N=N, T=n * dt_factor * wave.dx, save_every=1,
                               dt_factor=dt_factor)
    sim = Simulation(wave=wave, drops=drops, comp=comp)
    drops.update_forces(wave)
    out = []
    for _ in range(n):
        sim.step()
        if collect:
            out.append(collect(sim))
    return sim, out


def asymmetric_wave(amp=0.02):
    """An ambient field with no left-right symmetry, so R[eta_x] != 0 under the
    droplet even when it is not moving.  Without this, the quiescent vx0=0 case
    exchanges no horizontal momentum and EVERY mode passes trivially."""
    k1, k2 = 2 * np.pi / L, 2 * 2 * np.pi / L
    return amp * (np.sin(k1 * X) + 0.6 * np.sin(k2 * X + 0.7))


# ============================================================== T0: validate =

def t0():
    """The momentum functional is new.  If it is wrong, every T2 number is
    worthless -- so validate it on the droplet-free problem first."""
    print("\nT0  validating the momentum functional (no droplet)")
    pool = create_flat_pool(L, H)
    phys = PhysicalParams(sigma=70.0, rho=1.0, nu=0.0, g0=981.0,
                          gamma=0.0, Omega=0.0)

    # (a) sign: a rightward travelling wave must carry POSITIVE momentum
    gauss = 0.02 * np.exp(-2 * (X + 0.6) ** 2)
    for v, want in ((20.0, +1), (-20.0, -1)):
        IC = make_traveling_IC_flat(eta0=gauss, v=v, phys=phys, H=H, L=L)
        w = WaveSimulation(pool=pool, physical=phys, N=N, init=IC)
        p = fluid_momentum(w)
        check(f"travelling wave v={v:+.0f} carries momentum of matching sign",
              np.sign(p) == want, f"P_fluid = {p:+.4e} g/s")

    # (b) a symmetric standing wave carries none
    IC = InitialConditions(0.02 * np.cos(2 * np.pi * 3 * X / L), np.zeros(N))
    w = WaveSimulation(pool=pool, physical=phys, N=N, init=IC)
    p = fluid_momentum(w)
    check("symmetric standing wave carries no momentum", abs(p) < 1e-18,
          f"P_fluid = {p:+.3e} g/s")

    # (c) conservation under free evolution
    IC = make_traveling_IC_flat(eta0=gauss, v=20.0, phys=phys, H=H, L=L)
    w = WaveSimulation(pool=pool, physical=phys, N=N, init=IC)
    p0, e0 = fluid_momentum(w), w.energy()["total"]
    ps, es = [], []
    for _ in range(8000):
        w.step(DT)
        ps.append(fluid_momentum(w)); es.append(w.energy()["total"])
    ps, es = np.array(ps), np.array(es)
    dp = np.abs(ps - p0).max() / abs(p0)
    de = np.abs(es - e0).max() / abs(e0)
    check("P_fluid conserved under free evolution", dp < 1e-6,
          f"max |dP|/|P0| = {dp:.3e}  (P0 = {p0:+.4e})")
    check("E conserved under free evolution", de < 1e-6,
          f"max |dE|/|E0| = {de:.3e}")

    # (d) and it must not drift secularly -- compare first and second halves
    half = len(ps) // 2
    drift = abs(ps[half:].mean() - ps[:half].mean()) / abs(p0)
    check("no secular drift in P_fluid", drift < 1e-7,
          f"|mean(2nd half) - mean(1st half)|/|P0| = {drift:.3e}")


# ========================================================== T1/T2: the laws =

def sweep(n_steps=12000, dt_factor=1e-3, sigma=None, verbose=True):
    """Measure BOTH drifts in the same runs, for every mode.

    Returns {(mode, label): dict of raw and normalised drifts}.
    """
    cases = [("quiescent", None, vx0) for vx0 in (0.0, 1.0, 3.0, 8.0)]
    cases.append(("asym wave", asymmetric_wave(), 0.0))

    res = {}
    for mode in MODES:
        for label, eta0, vx0 in cases:
            wave, drops, m_a = build(mode=mode, eta0=eta0, vx0=vx0,
                                     y0=R + 0.05, sigma=sigma)
            sim, hist = run(wave, drops, n_steps, dt_factor=dt_factor,
                            collect=lambda s: (total_energy(s),
                                               total_momentum(s),
                                               fluid_momentum(s.wave),
                                               s.drops.drops[0].contact,
                                               s.drops.drops[0].vy))
            E = np.array([h[0] for h in hist])
            P = np.array([h[1] for h in hist])
            Pf = np.array([h[2] for h in hist])
            con = np.array([h[3] for h in hist], dtype=bool)
            vy = np.array([h[4] for h in hist])

            # impact KE, from the speed just before the first contact
            i0 = int(con.argmax()) if con.any() else 1
            ke = 0.5 * M * vy[max(i0 - 1, 0)] ** 2
            # momentum scale: the droplet's own if it has one, else the largest
            # fluid momentum the run actually reaches
            pscale = abs(M * vx0) if vx0 else max(np.abs(Pf).max(), 1e-30)

            res[(mode, label, vx0)] = dict(
                dE=E[-1] - E[0], dP=P[-1] - P[0], ke=ke, pscale=pscale,
                dE_n=(E[-1] - E[0]) / ke, dP_n=(P[-1] - P[0]) / pscale,
                bounces=int(np.sum(con[1:] & ~con[:-1])), m_a=m_a,
                # the full traces, kept so the figure can show the staircase
                # rather than only its endpoint
                E=E, P=P, con=con, dt=dt_factor * wave.dx)
            if verbose:
                r = res[(mode, label, vx0)]
                degenerate = (not vx0) and label == "quiescent"
                npn = "     n/a    " if degenerate else f"{r['dP_n']:+12.3e}"
                print(f"  {mode:>6} {label:>10} vx0={vx0:<4.1f} "
                      f"dE={r['dE_n']:+10.4f} KE   dP={npn} P0   "
                      f"(raw dP={r['dP']:+.3e}, {r['bounces']} bounces)")
    return res


def t1_t2():
    print("\nT1/T2  energy and momentum drift, both modes")
    print("       flat pool, inviscid, unshaken -> both laws must hold EXACTLY")
    res = sweep()

    print("\n-- verdicts --")
    # symmetry control: quiescent vx0=0 must exchange no momentum in ANY mode
    for mode in MODES:
        r = res[(mode, "quiescent", 0.0)]
        check(f"{mode:>6}: symmetric control exchanges no momentum",
              abs(r["dP"]) < 1e-12, f"raw dP = {r['dP']:+.3e}")

    # the actual discriminators
    print("  (the quiescent vx0=0 row has no momentum scale -- it is 0/0 by "
          "symmetry;\n   its RAW dP is the meaningful number, checked above)")
    for mode in MODES:
        worst_E = max(abs(res[(mode, lab, v)]["dE_n"])
                      for lab, v in [("quiescent", 1.0), ("quiescent", 3.0),
                                     ("quiescent", 8.0), ("asym wave", 0.0)])
        worst_P = max(abs(res[(mode, lab, v)]["dP_n"])
                      for lab, v in [("quiescent", 1.0), ("quiescent", 3.0),
                                     ("quiescent", 8.0), ("asym wave", 0.0)])
        print(f"  {mode:>6}: worst |dE| = {worst_E:9.4f} KE   "
              f"worst |dP| = {worst_P:11.3e} P0")
    return res


def t3(n_steps=8000):
    """Ghost is exactly the m_a/m -> infinity limit of real (the droplet sees an
    infinitely heavy fluid).  So the modes must converge as the kernel widens.
    This turns 'ghost is wrong' into 'ghost is an approximation, violated by
    THIS much at the actual m_a/m'."""
    print("\nT3  when does the ghost violation vanish?  (kernel-width sweep)")
    print(f"  {'s/dx':>6} {'m_a/m':>8} " +
          " ".join(f"{m+' dE':>12}" for m in MODES) + "   " +
          " ".join(f"{m+' dP':>12}" for m in MODES))
    rows = []
    for f in (1.0, 1.71, 3.0, 6.0, 12.0, 24.0):
        s = f * DX
        out = {}
        for mode in MODES:
            wave, drops, m_a = build(mode=mode, vx0=3.0, y0=R + 0.05, sigma=s)
            sim, hist = run(wave, drops, n_steps,
                            collect=lambda z: (total_energy(z), total_momentum(z)))
            E = np.array([h[0] for h in hist]); P = np.array([h[1] for h in hist])
            out[mode] = ((E[-1] - E[0]) / (0.5 * M * 2 * 981 * 0.05),
                         (P[-1] - P[0]) / abs(M * 3.0))
        rows.append((f, m_a / M, out))
        print(f"  {f:>6.2f} {m_a/M:>8.2f} " +
              " ".join(f"{out[m][0]:>12.4f}" for m in MODES) + "   " +
              " ".join(f"{out[m][1]:>12.3e}" for m in MODES))
    g = rows[-1][2]
    check("ghost converges to real as m_a/m -> infinity",
          abs(g["ghost"][0] - g["real"][0]) < 0.1,
          f"at m_a/m = {rows[-1][1]:.0f}: dE ghost {g['ghost'][0]:+.4f} "
          f"vs real {g['real'][0]:+.4f}")
    return rows


def long_run(n_steps=34000):
    """4m/m_a is a SINGLE-impact estimate.  Ghost's total injection grows with
    bounce count, so run the sweep's own ghost case (quiescent, vx0=3) far
    enough to see whether the per-bounce step stays that size."""
    print("\nLONG  ghost, quiescent vx0=3, integrated past 16 bounces")
    wave, drops, m_a = build(mode="ghost", vx0=3.0, y0=R + 0.05)
    sim, hist = run(wave, drops, n_steps,
                    collect=lambda s: (total_energy(s),
                                       s.drops.drops[0].contact,
                                       s.drops.drops[0].vy))
    E = np.array([h[0] for h in hist])
    con = np.array([h[1] for h in hist], dtype=bool)
    vy = np.array([h[2] for h in hist])
    i0 = int(con.argmax()) if con.any() else 1
    ke = 0.5 * M * vy[max(i0 - 1, 0)] ** 2
    onsets = np.where(con[1:] & ~con[:-1])[0] + 1
    dt = 1e-3 * wave.dx
    print(f"  m_a/m = {m_a/M:.2f}, single-impact estimate 4m/m_a = "
          f"{4 * M / m_a:.2f} KE per bounce")
    print(f"  {'bounce':>6} {'t [ms]':>8} {'(E-E0)/KE':>11} {'this one':>10}")
    prev = 0.0
    for k, i in enumerate(onsets, 1):
        # read the plateau this bounce settles on, i.e. just before the next
        j = onsets[k] - 1 if k < len(onsets) else len(E) - 1
        val = (E[j] - E[0]) / ke
        print(f"  {k:>6} {i * dt * 1e3:>8.1f} {val:>11.2f} {val - prev:>10.2f}")
        prev = val
    return onsets, E, ke


def save(res, rows, path=None):
    """Flatten the sweep and the kernel-width scan into one .npz.

    Keys are strings because npz has no tuples: "<mode>|<label>|<vx0>".
    """
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "conservation.npz")
    out = {}
    for (mode, label, vx0), r in res.items():
        key = f"{mode}|{label}|{vx0:g}"
        for field in ("dE", "dP", "ke", "pscale", "dE_n", "dP_n", "bounces",
                      "m_a", "dt"):
            out[f"{key}|{field}"] = r[field]
        out[f"{key}|E"] = r["E"]
        out[f"{key}|P"] = r["P"]
        out[f"{key}|con"] = r["con"]
    out["cases"] = np.array([f"{m}|{l}|{v:g}" for (m, l, v) in res])
    out["modes"] = np.array(MODES)
    # kernel-width scan: (s/dx, m_a/m, then dE and dP per mode)
    out["t3_sdx"] = np.array([r[0] for r in rows])
    out["t3_ma_over_m"] = np.array([r[1] for r in rows])
    for mode in MODES:
        out[f"t3_{mode}_dE"] = np.array([r[2][mode][0] for r in rows])
        out[f"t3_{mode}_dP"] = np.array([r[2][mode][1] for r in rows])
    out["setup"] = np.array([L, H, N, DX, DT, R, RHO_D, M])
    np.savez_compressed(path, **out)
    print(f"\n  wrote {path}")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", action="store_true", help="only validate the diagnostic")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--long", action="store_true",
                    help="ghost energy growth over many bounces")
    a = ap.parse_args()
    print(f"L={L} H={H} N={N} dx={DX:.5f} dt={DT:.3e}  m={M:.4e} g/cm")
    t0()
    if not a.t0 and not all(PASS):
        sys.exit("T0 FAILED -- the momentum functional is not trustworthy, "
                 "so no T2 number would mean anything. Stopping.")
    if a.long:
        long_run()
    elif not a.t0:
        res = t1_t2()
        rows = t3()
        save(res, rows)
    print("\n" + "=" * 62)
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    print("=" * 62)
