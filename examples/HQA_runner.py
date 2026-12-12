import numpy as np
import os
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, _ROOT)
from HQA import (
    PhysicalParams, ComputationalParams, InitialConditions,
    WaveSimulation, Simulation, DropSystem, Renderer,
    create_piecewise_pool, attach_mapping_to_pool,
)

# -------------------------------------------
# Load mapping matrices
# -------------------------------------------
M = np.loadtxt(os.path.join(_ROOT, 'M.txt'))
A1 = np.loadtxt(os.path.join(_ROOT, 'A1.txt'))
A2 = np.loadtxt(os.path.join(_ROOT, 'A2.txt'))
x_can = np.loadtxt(os.path.join(_ROOT, 'xi.txt'))

# -------------------------------------------
# Create piecewise pool
# -------------------------------------------
pool_params = [1.2, 1.0, 1.2,   # Lw1 Lw2 Lw3
               0.4, 0.4,        # Ls1 Ls2
               0.5, 3.0, 0.5]   # hw1 hw2 hw3

pool = create_piecewise_pool(pool_params, ratio_extra=40/21)

# Attach mapping matrices so DtoN uses canonical domain
attach_mapping_to_pool(pool, M, A1, A2, x_can, H_can=1.0)

# -------------------------------------------
# Physical and computational parameters
# -------------------------------------------
phys = PhysicalParams(
    sigma=70, rho=1, nu=0.001, g0=981,
    gamma=1, Omega=2*np.pi*0
)

comp = ComputationalParams(
    N=256, T=0.25,
    save_every=20, dt_factor=1e-3
)

# -------------------------------------------
# Initial condition
# -------------------------------------------
dx = pool.L / comp.N
X_s = np.arange(-pool.L/2, pool.L/2, dx)

eta0 = 0.08 * np.exp(-200*(X_s)**2) + 0.04
phi0 = np.zeros_like(eta0)

init = InitialConditions(eta0, phi0)

# -------------------------------------------
# Build simulation
# -------------------------------------------
wave = WaveSimulation(
    pool=pool,
    physical=phys,
    N=comp.N,
    init=init
)

drops = DropSystem()
sim = Simulation(wave=wave, drops=drops, comp=comp)

# -------------------------------------------
# Run
# -------------------------------------------
result = sim.run()

# -------------------------------------------
# Visualize
# -------------------------------------------
Renderer(4, (-0.7, 0.3)).interactive_viewer(result)
