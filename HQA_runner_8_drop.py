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

from HQA_v8 import (
    PhysicalParams, ComputationalParams, InitialConditions,
    WaveSimulation, DropSystem, ContactModel, PressureKernel,
    Renderer, Simulation, create_flat_pool,
)

# --- knobs ----------------------------------------------------------------
CONTACT_MODE = "ghost"      # "ghost" | "real"
CONTACT_TIME = 3e-3         # s; sets the spring constant
DASHPOT      = 0.0          # g/(s cm); 0 = perfectly elastic spring
DROP_H0      = 0.02         # cm; release height above the undisturbed surface

# --- 1. flat pool ---------------------------------------------------------
L_flat, H_flat = 6.0, 0.5
flat_pool = create_flat_pool(L_flat, H_flat)

# --- 2. physical parameters (shaking off for this first look) -------------
phys = PhysicalParams(sigma=70.0, rho=1.0, nu=0.0, g0=981.0,
                      gamma=0.0, Omega=2 * np.pi * 80)

# --- 3. computational parameters ------------------------------------------
comp = ComputationalParams(N=256, T=0.25, save_every=20, dt_factor=1e-3)

dx = L_flat / comp.N
X_s = np.arange(-L_flat / 2, L_flat / 2, dx)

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
drops.add_drop(x=0.0, y=R + DROP_H0, vx=0.0, vy=0.0, radius=R, density=RHO_D)

print(f"kernel width s = {s_kernel:.4f} cm ({s_kernel/dx:.2f} dx)")
print(f"m = {m:.4e} g/cm   m_added = {m_a:.4e} ({m_a/m:.2f} m)   mu = {mu:.4e}")
print(f"k = {model.k:.4e} g/(s^2 cm)   target t_c = {CONTACT_TIME*1e3:.1f} ms")
print(f"static compression m*g/k = {m*phys.g0/model.k:.3e} cm "
      f"({m*phys.g0/model.k/dx:.3f} dx)")
print(f"steps per contact ~ {CONTACT_TIME/(comp.dt_factor*dx):.0f}")
print(f"contact mode = {CONTACT_MODE}")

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
print(f"energy drift  (E - E0)/KE_impact = {(e[-1]-e[0])/ke_scale:+.3f}")
print(f"impacts (saved frames in contact): {int(contact.sum())} / {len(contact)}")
print(f"max penetration   {delta.max():.3e} cm")
print(f"peak normal force {F_N.max():.3f} dyn/cm  (droplet weight {m*phys.g0:.3f})")
print(f"horizontal drift  x: {x[0]:+.3e} -> {x[-1]:+.3e} cm   vx_final {vx[-1]:+.3e} cm/s")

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
