
import numpy as np
from scipy.fft import fft, ifft, fftfreq
# Load mapping matrices (as in your original code)
import os
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, _ROOT)
from HQA import (
    Pool,
    PhysicalParams,
    ComputationalParams,
    InitialConditions,
    WaveSimulation,
    ConversionMatrices,
    create_flat_pool,
    make_traveling_IC_flat,
    DropSystem,
    Renderer,
    Simulation
)
# ============================================================
# NEW CALLER — NO DROPS  (regression test: identical physics)
# ============================================================

# --- 1. Flat pool ---
L_flat = 6.0
H_flat = 0.5
flat_pool = create_flat_pool(L_flat, H_flat)

# --- 2. Physical parameters (same as your old test) ---
phys = PhysicalParams(
    sigma=70.0,
    rho=1.0,
    nu=0.0,
    g0=981.0,
    gamma=0.0,
    Omega=2 * np.pi * 80,
)

# --- 3. Computational parameters ---
comp = ComputationalParams(
    N=256,
    T=0.2,
    save_every=20,
    dt_factor=1e-3,
)


# --- 4. Spatial grid (same way you computed Gaussian before) ---
dx = L_flat / comp.N
X_s = np.arange(-L_flat/2, L_flat/2, dx)

# --- 5. Initial η (same Gaussian) ---
gaussian = 0.3 * np.exp(-2 * (X_s + 0.6)**2)
v_wave = 20.0

# --- 6. Traveling-wave φ initial condition ---
IC = make_traveling_IC_flat(
    eta0=gaussian,
    v=v_wave,
    phys=phys,
    H=H_flat,
    L=L_flat,
)

# --- 7. Build WaveSimulation ---
wave = WaveSimulation(
    pool=flat_pool,
    physical=phys,
    N=comp.N,
    init=IC
)

# --- 8. Empty drop system (NO DROPS) ---
drops = DropSystem()     # no drops added

# --- 9. Renderer (no live drawing) ---
renderer = Renderer(
    draw_radius=3,
    ylims=(-0.7, 0.7),
    interactive=False
)

# --- 10. Simulation object ---
sim = Simulation(
    wave=wave,
    drops=drops,
    comp=comp,
    renderer=None  # no real-time drawing
)

# --- 11. Run simulation (physics only) ---
result = sim.run()

# --- 12. Interactive viewer (old behavior replicated) ---
renderer.interactive_viewer(
    result,
    draw_radius=3,
    ylims=(-0.7, 0.7)
)

# Optional export:
# renderer.export_animation(result, "flat_pool_sim_new.mp4", fps=30)
