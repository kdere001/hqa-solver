"""
Single droplet on a flat pool: linear-spring contact + surface-gradient drive.

The droplet is a cylinder (the geometry is 2D), so mass, force and spring
constant are all PER UNIT TRANSVERSE LENGTH.  Penetration and slope are read
through a Gaussian footprint kernel; the reaction is fed back into the phi
equation as a pressure built from that same kernel.

  contact_mode = "ghost"  measure against a droplet-free fork made at impact
  contact_mode = "real"   measure against the actual surface

See the note at the bottom about what "ghost" costs you.
"""
import numpy as np

import os
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, _ROOT)
from HQA import (
    PhysicalParams, ComputationalParams, InitialConditions,
    WaveSimulation, DropSystem, ContactModel, PressureKernel,
    Renderer, Simulation, create_flat_pool, faraday_threshold,
)

# --- knobs ----------------------------------------------------------------
CONTACT_MODE = "hybrid"     # "hybrid" | "real" | "ghost"  (see README)
CONTACT_TIME = 3e-3         # s; sets the spring constant
DASHPOT      = 0.0          # g/(s cm); 0 = perfectly elastic spring
DROP_H0      = 0.10         # cm; release height above the undisturbed surface
DROP_VX0     = 3.0          # cm/s; initial horizontal velocity

# --- bath shaking ---------------------------------------------------------
# A droplet on a STILL bath damps out: it hands ~87% of its kinetic energy to
# the wave field on every impact (that is the added-mass recoil, and real
# droplets lose a comparable fraction).  No spring constant fixes that -- the
# loss floor is set by m_a/m, not by k.  What keeps a real droplet bouncing at
# constant height is the vibrating bath, which resupplies that energy each cycle.
#
# SHAKE_RATIO is gamma/gamma_Faraday.  Below 1 the bath's own free waves decay,
# so nothing patterns spontaneously, but the standing wave the droplet builds
# with its own impacts survives -- and the closer to 1, the longer it survives.
# That is the walker regime.  Set SHAKE_RATIO = 0 for a still bath.
# 0.80 is converged (N=256 vs 512 and dt halved agree to 3 digits over 1 s);
# 0.90 is NOT -- there the dynamics are chaotic and dt-sensitive.
SHAKE_RATIO  = 0.80
DRIVE_HZ     = 80.0
VISCOSITY    = 0.02         # needed: at nu=0 the Faraday threshold is zero

# --- 1. flat pool ---------------------------------------------------------
L_flat, H_flat = 6.0, 0.5
flat_pool = create_flat_pool(L_flat, H_flat)

# --- 2. physical parameters (shaking off for this first look) -------------
phys = PhysicalParams(sigma=70.0, rho=1.0, nu=VISCOSITY, g0=981.0,
                      gamma=0.0, Omega=2 * np.pi * DRIVE_HZ)

# --- 3. computational parameters ------------------------------------------
comp = ComputationalParams(N=256, T=1.0 if SHAKE_RATIO else 0.25,
                           save_every=20, dt_factor=1e-3)

dx = L_flat / comp.N
X_s = np.arange(-L_flat / 2, L_flat / 2, dx)

# --- 3b. set the shaking amplitude relative to the measured threshold ------
if SHAKE_RATIO:
    gamma_F = faraday_threshold(flat_pool, phys, comp.N, comp.dt_factor * dx)
    phys.gamma = SHAKE_RATIO * gamma_F
    print(f"Faraday threshold gamma_F = {gamma_F:.3f} at nu={VISCOSITY}, "
          f"{DRIVE_HZ:.0f} Hz drive")
    print(f"running at gamma = {phys.gamma:.3f}  ({SHAKE_RATIO:.2f} x threshold, "
          f"subcritical)")
else:
    print("bath NOT shaking -- the droplet will damp out in a few bounces")

# --- 4. quiescent bath ----------------------------------------------------
IC = InitialConditions(np.zeros(comp.N), np.zeros(comp.N))

wave = WaveSimulation(pool=flat_pool, physical=phys, N=comp.N, init=IC)

# --- 5. droplet -----------------------------------------------------------
R, RHO_D = 0.04, 0.95
m = RHO_D * np.pi * R ** 2

# The spring must be derived from the REDUCED mass mu = m*m_a/(m+m_a): pressing
# on the fluid entrains fluid with the droplet, so the contact oscillator does
# not run on m alone.  Probe the added mass with the kernel we are about to use.
s_kernel = max(R, 1.5 * dx)
m_a = PressureKernel(X_s, L_flat, dx, s_kernel).added_mass(flat_pool, phys.rho)
mu = m * m_a / (m + m_a)

model = ContactModel.from_contact_time(CONTACT_TIME, m, m_a,
                                       c=DASHPOT, mode=CONTACT_MODE)
drops = DropSystem(model=model)
drops.add_drop(x=0.0, y=R + DROP_H0, vx=DROP_VX0, vy=0.0, radius=R, density=RHO_D)

print(f"kernel width s = {s_kernel:.4f} cm ({s_kernel/dx:.2f} dx)")
print(f"m = {m:.4e} g/cm   m_added = {m_a:.4e} ({m_a/m:.2f} m)   mu = {mu:.4e}")
print(f"k = {model.k:.4e} g/(s^2 cm)   target t_c = {CONTACT_TIME*1e3:.1f} ms")
print(f"static compression m*g/k = {m*phys.g0/model.k:.3e} cm "
      f"({m*phys.g0/model.k/dx:.3f} dx)")
print(f"steps per contact ~ {CONTACT_TIME/(comp.dt_factor*dx):.0f}")
print(f"contact mode = {CONTACT_MODE}")
print(f"released {DROP_H0*1e4:.0f} um up with vx = {DROP_VX0:g} cm/s")

# --- 6. run ---------------------------------------------------------------
sim = Simulation(wave=wave, drops=drops, comp=comp, renderer=None)
result = sim.run()

# --- 7. diagnostics -------------------------------------------------------
traj = np.array([fr[0] for fr in result.drop_states])   # (n_saves, 7)
x, y, vx, vy, contact, delta, F_N = traj.T
e = result.energies
ke_scale = 0.5 * m * 2 * phys.g0 * DROP_H0

print(f"\nvolume drift  max|mean(eta) - mean(eta)_0| = "
      f"{np.abs(result.volumes - result.volumes[0]).max():.2e}")
if SHAKE_RATIO:
    print("energy drift  n/a -- the shaking bath does work on the system, so the "
          "budget is\n              not expected to close (set SHAKE_RATIO=0 to check it)")
else:
    print(f"energy drift  (E - E0)/KE_impact = {(e[-1]-e[0])/ke_scale:+.3f}")
print(f"impacts (saved frames in contact): {int(contact.sum())} / {len(contact)}")
print(f"max penetration   {delta.max():.3e} cm")
print(f"peak normal force {F_N.max():.3f} dyn/cm  (droplet weight {m*phys.g0:.3f})")
print(f"horizontal drift  x: {x[0]:+.3e} -> {x[-1]:+.3e} cm   vx_final {vx[-1]:+.3e} cm/s")

# bounce apexes: is the droplet sustaining, or dying out?
ap, i = [], 0
c = contact.astype(bool)
while i < len(c):
    if not c[i]:
        j = i
        while j < len(c) and not c[j]:
            j += 1
        if j < len(c) and i > 0:
            ap.append((y[i:j].max() - R) * 1e4)
        i = j
    else:
        i += 1
ap = np.array(ap)
if len(ap) >= 3:
    print(f"\nbounces: {len(ap)}   apex first {ap[0]:.1f} um -> last-5 mean "
          f"{ap[-5:].mean():.1f} um  "
          f"({'SUSTAINED' if ap[-5:].mean() > 0.4*ap[0] else 'dying out'})")
    sp = np.abs(np.fft.rfft(result.surfaces[-1])); sp[0] = 0
    kF_n = int(np.argmax(sp))
    print(f"surface spectrum peaks at box mode n={kF_n} "
          f"(k={2*np.pi*kF_n/L_flat:.2f} 1/cm), amplitude "
          f"{np.abs(result.surfaces[-1]).max()*1e4:.1f} um")

if CONTACT_MODE == "ghost":
    print("\nNOTE: ghost mode reads the penetration off a surface the droplet is not")
    print("      pushing on, so read and spread are no longer adjoint and each impact")
    print(f"      injects about 4m/m_a = {4*m/m_a:.2f} x the impact kinetic energy.")
    print("      Re-run with CONTACT_MODE='real' to see an energy-neutral bounce.")

# --- 8. view --------------------------------------------------------------
if __name__ == "__main__":
    import sys
    if "--no-show" not in sys.argv:
        Renderer(draw_radius=1.0, ylims=(-0.12, 0.12)).interactive_viewer(result)
