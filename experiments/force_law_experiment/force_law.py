"""
Does F = min(F_max, k*delta^(-n)) reproduce walker phenomenology better than
the linear spring F = k*delta?

Primary test is the BOUNCING MODE sequence against Bush (Annu. Rev. Fluid Mech.
2015) Fig. 2, because that diagram is a map of purely VERTICAL dynamics -- which
is what the force law controls -- and it gives five labelled bands to score
against rather than a single number.

Reading Bush Fig. 2 at Vi ~ 0.65, with gamma_F/g = 4.2:

    gamma/g < 0.5      coalescence
    0.5 - 1.6          (1,1)
    1.6 - 2.3          (2,2)
    2.3 - 2.5          (4,3)
    2.5 - 3.3          (2,1)
    3.3 - 4.2          walk

Our operating point lands there almost exactly, by luck: Vi = omega*sqrt(rho
a^3/sigma) = 0.65 needs a ~ 0.33 mm in Bush's 20 cS oil but a ~ 0.49 mm in water
(sigma is 3.4x larger), and our R = 0.05 cm gives Vi = 0.672. Our measured
gamma_F/g = 4.144 against his 4.2.

IMPORTANT FRAMING: this model rests on many assumptions (2D, linearised waves,
a lumped contact).  Failing to reproduce Bush's diagram does NOT make it a bad
model -- it maps where the model applies, and the answer may simply be "not in
this velocity/parameter regime".

--t0 is the CONSERVATION GATE, and it must pass before any mode label below
means anything.  `contact_force` and `contact_potential` are a force/potential
pair that HQA keeps separately; if they disagree, the energy diagnostic is
measuring a potential the droplet does not actually feel and every number
downstream is fiction.  The gate was pre-registered in PLAN.md and is run here
rather than asserted, because the capped law PASSES it -- conservation is not
why the capped law was abandoned, and that only means something if measured.

Run:  python experiments/force_law_experiment/force_law.py --t0
      python experiments/force_law_experiment/force_law.py --law all
      python experiments/force_law_experiment/force_law.py --law capped --n 0.5
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           os.path.join(_ROOT, "experiments", "ghost_method_experiment"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from HQA import (PhysicalParams, InitialConditions, WaveSimulation,
                    DropSystem, ContactModel, PressureKernel, create_flat_pool,
                    stokes_drag_per_length, energy_barrier)
from mode_classifier import classify, impacts_from_contact

# ------------------------------------------------------------------ setup --
L, H, N = 8.0, 3.0, 256
DX, DT = L / N, 1e-3 * (L / N)
X = np.arange(-L / 2, L / 2, DX)
R, RHO_D = 0.05, 0.95
M_DROP = RHO_D * np.pi * R ** 2
NU, F_DRIVE = 0.2, 80.0
GAMMA_F = 4.1442                 # measured for this pool; Bush's is 4.2
T_CONTACT = 3e-3
H0 = 0.05                        # release height, cm

VI = 2 * np.pi * F_DRIVE * np.sqrt(1.0 * R ** 3 / 70.0)

# A representative impact depth, the yardstick for "is delta_eq reachable?".
# Not a free parameter and not a guess: the linear spring's own penetration
# depth over the gamma sweep runs 104 um (gamma/g = 0.30) to 439 um (4.20),
# median 163 um, so 250 um is a mid-band value.  `plot_force_law` prefers the
# MEASURED range from sweep_linear.npz when it is present, and falls back to
# this only when it is not.
#
# Caveat worth keeping: this is the LINEAR law's depth.  A decaying law is
# softer at depth, so the same impact energy pushes further -- which is why
# n=1.5 sinks at gamma=0.30 even though its delta_eq = 130 um exceeds the
# 104 um the linear spring reaches there.  The yardstick orders the laws
# correctly; it does not predict the exact crossing.
DELTA_IMPACT = 250e-4            # cm


def build(gamma, law, n=0.5, delta_c=50e-4, F_max=None, h0=H0, frozen=False,
          nu=NU, air_drag=True, vx0=0.0, eta0=None):
    """frozen=True: the wave field never feels the droplet (see `run`), so the
    droplet bounces on a flat, non-responding surface. Removing the wave also
    removes its dissipation -- 87% of impact energy normally goes into waves --
    so the spring is re-matched to the coupled case in BOTH contact time and
    restitution, leaving the WAVE FIELD as the only thing taken away:
        k  -> m*(pi/t_c)^2      (bare mass, no entrained fluid)
        c  -> 2*zeta*sqrt(k*m)  with zeta giving e = sqrt(1-4 m m_a/(m+m_a)^2)
    """
    pool = create_flat_pool(L, H)
    phys = PhysicalParams(sigma=70.0, rho=1.0, nu=nu, g0=981.0,
                          gamma=gamma, Omega=2 * np.pi * F_DRIVE)
    s = max(R, 1.5 * DX)
    m_a = PressureKernel(X, L, DX, s).added_mass(pool, phys.rho)
    mu = M_DROP * m_a / (M_DROP + m_a)
    k = mu * (np.pi / T_CONTACT) ** 2
    if frozen:
        # Calibrated NUMERICALLY (least_squares on k and c) so the frozen system
        # matches the coupled one in BOTH properties that govern phase locking:
        #   restitution e = 0.4764  and  contact time t_c = 3.500 ms
        # both to 0.00%.  The analytic zeta -> e formula is wrong here because
        # the max(F,0) clamp ends contact early rather than at delta = 0, and
        # the two-body e = 0.356 is itself off because t_c exceeds the
        # wave-escape time s/c_min = 1.75 ms.
        k, c_d = 7156.6, 3.3522
    else:
        c_d = 0.0

    drag = stokes_drag_per_length(R) if air_drag else 0.0
    if law == "linear":
        model = ContactModel(k=k, c=c_d, mode="real", kernel_sigma=s,
                             air_drag=drag)
    else:
        # F_max from the Wagner 2*pi estimate, FIXED for the run, using the
        # impact speed implied by the release height (per the project decision
        # not to update it per impact).
        if F_max is None:
            v = np.sqrt(2 * 981.0 * h0)
            F_max = 2 * np.pi * phys.rho * R * v ** 2
        model = ContactModel(k=k, c=c_d, mode="real", kernel_sigma=s,
                             air_drag=drag,
                             force_law="capped_power",
                             F_max=F_max, delta_c=delta_c, n=n)
    eta_init = np.zeros(N) if eta0 is None else eta0.copy()
    wave = WaveSimulation(pool=pool, physical=phys, N=N,
                          init=InitialConditions(eta_init, np.zeros(N)))
    drops = DropSystem(model=model)
    drops.add_drop(0.0, R + h0, vx0, 0.0, radius=R, density=RHO_D)
    drops.bind(wave)
    drops.update_forces(wave)
    return wave, drops, model


def run(wave, drops, T, frozen=False):
    """Returns (times, contact, delta, y, punched).

    frozen=True feeds None instead of the droplet pressure to the wave, so the
    surface never responds. Started from rest it stays at eta = 0 exactly, and
    the droplet bounces on a flat non-moving surface in the shaking frame.
    """
    ts, con, dl, ys = [], [], [], []
    punched = False
    d = drops.drops[0]
    for _ in range(int(T / DT)):
        g = wave.g_of_t()
        P = None if frozen else drops.pressure
        wave.kick(DT / 2, P); drops.kick(DT / 2, g)
        wave.drift(DT); drops.drift(DT)
        if drops.ghost is not None:
            drops.ghost.step(DT)
        drops.update_forces(wave)
        P = None if frozen else drops.pressure
        wave.kick(DT / 2, P); drops.kick(DT / 2, g)
        drops.manage_ghost(wave)
        ts.append(wave.t); con.append(d.contact); dl.append(d.delta); ys.append(d.y)
        # punch-through: the droplet is sinking and far past the crossover
        if d.delta > 40 * (drops.model.delta_c or 1e9) or d.y < -0.5:
            punched = True
            break
        if not np.isfinite(d.y):
            punched = True
            break
    return (np.array(ts), np.array(con, bool), np.array(dl), np.array(ys),
            punched)


def sweep(law, n=0.5, delta_c=50e-4, T=2.0, gammas=None, frozen=False):
    if gammas is None:
        gammas = np.round(np.arange(0.3, 4.21, 0.15), 3)
    print(f"\n{'='*78}")
    tag = "linear spring" if law == "linear" else \
          f"capped power  n={n}  delta_c={delta_c*1e4:.0f}um"
    if frozen:
        tag += "   [FROZEN SURFACE: wave does not respond; k,c matched]"
    _, _, m0 = build(1.0, law, n, delta_c, frozen=frozen)
    bar = energy_barrier(m0)
    ke = 0.5 * M_DROP * 2 * 981.0 * H0
    print(f"{tag}   Vi={VI:.3f}   gamma_F={GAMMA_F}   R={R*10:.1f}mm")
    if law != "linear":
        print(f"  F_max={m0.F_max:.1f} dyn/cm ({m0.F_max/(M_DROP*981):.1f}x weight)   "
              f"barrier={'inf' if np.isinf(bar) else f'{bar:.4f}'} erg/cm   "
              f"release KE={ke:.4f}")
    print(f"{'='*78}")
    print(f"  {'gamma/g':>8} {'g/gF':>6} {'mode':>9} {'impacts':>8} "
          f"{'d_max/d_c':>10} {'ratio':>7}   Bush at Vi~0.65")
    rows = []
    for gam in gammas:
        wave, drops, model = build(gam, law, n, delta_c, frozen=frozen)
        t, con, dl, ys, punched = run(wave, drops, T, frozen=frozen)
        if punched:
            lab, info = "PUNCH", {}
        else:
            imp = impacts_from_contact(t, con)
            lab, info = classify(imp, F_DRIVE)
        dmax = dl.max() if dl.size else 0.0
        ratio = info.get("ratio", float("nan"))
        dc = model.delta_c if model.delta_c else float("nan")
        bush = ("coalescence" if gam < 0.5 else "(1,1)" if gam < 1.6 else
                "(2,2)" if gam < 2.3 else "(4,3)" if gam < 2.5 else
                "(2,1)" if gam < 3.3 else "walk")
        print(f"  {gam:>8.2f} {gam/GAMMA_F:>6.2f} {lab:>9} "
              f"{info.get('n_impacts',0):>8} {dmax/dc:>10.2f} {ratio:>7.3f}   {bush}")
        rows.append(dict(gamma=gam, mode=lab, bush=bush, dmax=dmax,
                         ratio=ratio, punched=punched))
    save(law, n, delta_c, rows, m0, frozen=frozen)
    return rows


# ====================================================== T0: conservation gate

def conservation_gate(law, n=0.5, delta_c=50e-4, T=0.35, vx0=3.0, dt=None):
    """Energy and momentum drift at gamma=0, inviscid, no air drag.

    That is the regime where both laws hold EXACTLY, so any drift belongs to
    the contact model rather than to the physics.  vx0 != 0 matters: with the
    droplet at rest on a symmetric field, R[eta_x] = 0 and the momentum test
    passes trivially in every mode and for every force law.
    """
    from conservation import fluid_momentum

    dt = DT if dt is None else dt
    wave, drops, model = build(0.0, law, n, delta_c, nu=0.0, air_drag=False,
                               vx0=vx0)
    E, P = [], []
    for _ in range(int(T / dt)):
        g = wave.g_of_t()
        wave.kick(dt / 2, drops.pressure); drops.kick(dt / 2, g)
        wave.drift(dt); drops.drift(dt)
        drops.update_forces(wave)
        wave.kick(dt / 2, drops.pressure); drops.kick(dt / 2, g)
        E.append(wave.energy()["total"] + drops.energy(g)["total"])
        P.append(fluid_momentum(wave)
                 + sum(d.mass * d.vx for d in drops.drops))
    E, P = np.array(E), np.array(P)
    dE = np.abs(E - E[0]).max() / abs(E[0])
    dP = np.abs(P - P[0]).max() / abs(P[0])
    return dE, dP, model


def t0(T=0.35):
    """The gate, and it is deliberately NOT an absolute tolerance on energy.

    Momentum is a quadratic invariant that the symplectic step preserves
    exactly, so it is the sharp instrument: it must sit at machine precision,
    and it does so independently of dt.  Energy carries the usual
    shadow-Hamiltonian error, so the honest question is not "is it small" but
    "does it CONVERGE" -- a genuine inconsistency between `contact_force` and
    `contact_potential` would be dt-independent, while integrator error falls
    as O(dt^2).  Halving dt is what separates the two.

    This matters here because the capped law's force jumps 0 -> F_max
    discontinuously at contact onset.  That is an impulsive contact, and it
    costs ~200x in absolute energy error without being a leak at all.
    """
    print(f"\n{'='*78}")
    print("T0  conservation gate -- gamma=0, nu=0, no air drag, vx0=3 cm/s")
    print("    both laws hold EXACTLY here, so any genuine drift is the contact model")
    print(f"{'='*78}")
    print(f"  {'law':>14} {'dt/dt0':>7} {'max|dE|/E0':>12} {'E ratio':>8} "
          f"{'max|dP|/P0':>12}   verdict")
    ok = True
    for label, law, n in (("linear", "linear", 1.0),
                          ("capped  n=0.5", "capped", 0.5),
                          ("capped  n=1.5", "capped", 1.5)):
        dEs = []
        for f in (1.0, 0.5):
            dE, dP, _ = conservation_gate(law, n=n, T=T, dt=DT * f)
            dEs.append(dE)
            ratio = dEs[0] / dE if len(dEs) > 1 else None
            # momentum: exact invariant, must be at machine precision
            # energy:   must at least halve when dt halves (O(dt^2) is 4x)
            good = dP < 1e-10 and (ratio is None or ratio > 2.0)
            ok &= good
            print(f"  {label:>14} {f:>7.2f} {dE:>12.3e} "
                  f"{'' if ratio is None else f'{ratio:8.2f}'}"
                  f"{'' if ratio is not None else ' '*8} {dP:>12.3e}   "
                  f"{'PASS' if good else 'FAIL'}")
    print()
    if ok:
        print("  Momentum is conserved to ~1e-14 for BOTH laws, independently of dt,")
        print("  and the energy error converges as O(dt^2).  So `contact_force` and")
        print("  `contact_potential` are consistent for the capped law too:")
        print("  CONSERVATION IS NOT WHY IT WAS ABANDONED.  The reason is in the")
        print("  sweep below -- a decaying force law has an unstable resting state.")
        print("  The capped law's ~200x larger energy error is its discontinuous")
        print("  force at contact onset, an impulsive contact, not a leak.")
    else:
        print("  A law failed the gate.  If momentum is off, the contact exchange is")
        print("  not antisymmetric; if the energy error does not converge, F and U")
        print("  disagree.  Either way no mode label from the sweep can be trusted.")
    return ok


def save(law, n, delta_c, rows, model, frozen=False):
    tag = "linear" if law == "linear" else f"capped_n{n:g}"
    if frozen:
        tag += "_frozen"
    path = os.path.join(_HERE, f"sweep_{tag}.npz")
    np.savez_compressed(
        path,
        gamma=np.array([r["gamma"] for r in rows], float),
        mode=np.array([r["mode"] for r in rows]),
        bush=np.array([r["bush"] for r in rows]),
        dmax=np.array([r["dmax"] for r in rows], float),
        ratio=np.array([r["ratio"] for r in rows], float),
        punched=np.array([r["punched"] for r in rows], bool),
        law=law, n=n, delta_c=delta_c, frozen=frozen,
        F_max=(model.F_max if model.F_max else np.nan),
        k=model.k, m_drop=M_DROP, radius=R, gamma_f=GAMMA_F, vi=VI,
        g0=981.0, h0=H0, t_contact=T_CONTACT)
    print(f"  wrote {path}")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--law", default="linear",
                    choices=["linear", "capped", "all"])
    ap.add_argument("--t0", action="store_true",
                    help="run only the conservation gate")
    ap.add_argument("--n", type=float, default=0.5)
    ap.add_argument("--delta-c", type=float, default=50e-4)
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--frozen", action="store_true",
                    help="wave does not respond to the droplet; k,c re-matched")
    a = ap.parse_args()
    if a.t0:
        sys.exit(0 if t0() else 1)
    t0()
    if a.law == "all":
        sweep("linear", 1.0, a.delta_c, a.T, frozen=a.frozen)
        sweep("capped", 0.5, a.delta_c, a.T, frozen=a.frozen)
        sweep("capped", 1.5, a.delta_c, a.T, frozen=a.frozen)
    else:
        sweep(a.law, a.n, a.delta_c, a.T, frozen=a.frozen)
