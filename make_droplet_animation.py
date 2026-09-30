"""
Animate a bouncing droplet on a flat pool.

The visual problem this solves: the droplet radius (0.04 cm) is ~5x the wave
amplitude (~0.008 cm), so a single equal-aspect view shows either a true-shape
droplet on a dead-flat surface, or visible waves with a badly distorted droplet.
So the figure carries three panels:

  1. near field, TRUE aspect ratio  -- the bounce and the contact dimple
  2. full domain, vertically exaggerated -- the radiated wave train
  3. time traces with a moving cursor -- south-pole height and normal force

Usage:
    python make_droplet_animation.py [--mode real|ghost] [--out FILE.mp4]

Writes to figures/ by default, which .gitignore keeps out of the repo.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

from HQA_v8 import (PhysicalParams, ComputationalParams, InitialConditions,
                    WaveSimulation, DropSystem, ContactModel, PressureKernel,
                    Simulation, create_flat_pool, faraday_threshold)

p = argparse.ArgumentParser()
p.add_argument("--mode", default="real", choices=["real", "ghost"])
p.add_argument("--shake", type=float, default=0.90,
               help="gamma / gamma_Faraday. Below 1 the bath's free waves decay "
                    "but the droplet's own wave survives. 0 = still bath.")
p.add_argument("--drive-hz", type=float, default=80.0)
p.add_argument("--nu", type=float, default=0.02)
p.add_argument("--out", default=None,
               help="output file; defaults to figures/droplet_bounce_<mode>.mp4")
p.add_argument("--T", type=float, default=None)
p.add_argument("--fps", type=int, default=30)
p.add_argument("--save-every", type=int, default=12)
args = p.parse_args()

if args.T is None:
    args.T = 0.8 if args.shake else 0.15
if args.out is None:
    # generated media lives in figures/, which .gitignore already keeps out
    os.makedirs("figures", exist_ok=True)
    tag = f"shaken{args.shake:g}" if args.shake else "still"
    args.out = f"figures/droplet_bounce_{args.mode}_{tag}.mp4"
else:
    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)

# --- run ------------------------------------------------------------------
L, H, N = 6.0, 0.5, 256
dx = L / N
R, RHO_D = 0.04, 0.95
m = RHO_D * np.pi * R ** 2

X = np.arange(-L / 2, L / 2, dx)
nu = args.nu if args.shake else 0.0
phys = PhysicalParams(sigma=70.0, rho=1.0, nu=nu, g0=981.0,
                      gamma=0.0, Omega=2 * np.pi * args.drive_hz)
pool = create_flat_pool(L, H)
if args.shake:
    gamma_F = faraday_threshold(pool, phys, N, 1e-3 * dx)
    phys.gamma = args.shake * gamma_F
    print(f"Faraday threshold {gamma_F:.3f}; running at gamma={phys.gamma:.3f} "
          f"({args.shake:.2f}x, subcritical)")
m_a = PressureKernel(X, L, dx, max(R, 1.5 * dx)).added_mass(pool, phys.rho)

wave = WaveSimulation(pool=pool, physical=phys, N=N,
                      init=InitialConditions(np.zeros(N), np.zeros(N)))
drops = DropSystem(model=ContactModel.from_contact_time(3e-3, m, m_a, mode=args.mode))
drops.add_drop(0.0, R + 0.02, 0.0, 0.0, radius=R, density=RHO_D)

comp = ComputationalParams(N=N, T=args.T, save_every=args.save_every)
res = Simulation(wave=wave, drops=drops, comp=comp).run()

traj = np.array([f[0] for f in res.drop_states])
x_d, y_d, vx, vy, contact, delta, F_N = traj.T
t_ms = res.times * 1e3
n = len(res.surfaces)
south = (y_d - R) * 1e4                     # south-pole height, um (1 cm = 1e4 um)
eta_um = res.surfaces * 1e4          # um
weight = m * phys.g0
frame_dt = (res.times[1] - res.times[0]) * 1e3
slowdown = 1000.0 / (args.fps * frame_dt)   # real-time seconds per video second

print(f"mode={args.mode}  frames={n}  frame step={frame_dt:.3f} ms  "
      f"slow-motion {slowdown:.0f}x")

# --- figure ---------------------------------------------------------------
fig = plt.figure(figsize=(13, 8.5))
gs = fig.add_gridspec(3, 1, height_ratios=[3.0, 2.0, 2.2], hspace=0.45)
ax1, ax2, ax3 = (fig.add_subplot(gs[i]) for i in range(3))

NEAR = 0.32
ylo, yhi = -0.035, max(0.075, y_d.max() + R + 0.01)

# panel 1: near field, true aspect
ax1.set_xlim(-NEAR, NEAR); ax1.set_ylim(ylo, yhi)
ax1.set_aspect("equal", "box")
ax1.set_ylabel("z [cm]"); ax1.grid(alpha=0.25)
surf1, = ax1.plot([], [], color="tab:blue", lw=2)
fill1 = [None]
blob = plt.Circle((0, 0), R, color="red", zorder=5)
ax1.add_patch(blob)
title1 = ax1.set_title("")

# panel 2: full domain, vertically exaggerated
amp = max(np.abs(eta_um).max(), 1e-3)
ax2.set_xlim(-L / 2, L / 2); ax2.set_ylim(-1.25 * amp, 1.25 * amp)
ax2.set_xlabel("x [cm]"); ax2.set_ylabel(r"$\eta$ [$\mu$m]")
ax2.grid(alpha=0.25)
ax2.set_title("full domain — vertical scale exaggerated (radiated waves)",
              fontsize=10)
surf2, = ax2.plot([], [], color="tab:blue", lw=1.3)
mark2, = ax2.plot([], [], "o", color="red", ms=7, zorder=5)

# panel 3: traces
ax3.plot(t_ms, south, color="tab:blue", lw=1.4)
ax3.axhline(0, ls="--", lw=0.8, color="k")
ax3.set_xlabel("t [ms]"); ax3.set_ylabel(r"south pole [$\mu$m]", color="tab:blue")
ax3.tick_params(axis="y", labelcolor="tab:blue"); ax3.grid(alpha=0.25)
ax3b = ax3.twinx()
ax3b.plot(t_ms, F_N / weight, color="tab:orange", lw=1.1, alpha=0.85)
ax3b.set_ylabel(r"$F_N / mg$", color="tab:orange")
ax3b.tick_params(axis="y", labelcolor="tab:orange")
cursor = ax3.axvline(t_ms[0], color="k", lw=1.2)
ax3.set_xlim(t_ms[0], t_ms[-1])

shake_txt = (f"bath shaken at {phys.gamma:.2f}g, {args.shake:.2f}× Faraday "
             f"threshold (subcritical)" if args.shake else "still bath")
fig.suptitle(f"Bouncing droplet — {shake_txt}\n"
             f"contact mode '{args.mode}', k={drops.model.k:.0f} g/s²cm, "
             f"{slowdown:.0f}× slow motion", fontsize=11)


def update(i):
    e = res.surfaces[i]
    surf1.set_data(res.X_s, e)
    if fill1[0] is not None:
        fill1[0].remove()
    fill1[0] = ax1.fill_between(res.X_s, ylo, e, color="lightblue", alpha=0.55)
    blob.center = (x_d[i], y_d[i])
    blob.set_color("orangered" if contact[i] else "red")

    surf2.set_data(res.X_s, eta_um[i])
    mark2.set_data([x_d[i]], [eta_um[i][np.argmin(np.abs(res.X_s - x_d[i]))]])

    cursor.set_xdata([t_ms[i], t_ms[i]])
    state = "CONTACT" if contact[i] else "flight"
    title1.set_text(f"t = {t_ms[i]:6.2f} ms    {state}    "
                    f"δ = {delta[i]*1e4:+6.1f} µm    "
                    f"$F_N/mg$ = {F_N[i]/weight:5.2f}")
    return surf1, blob, surf2, mark2, cursor, title1


anim = animation.FuncAnimation(fig, update, frames=n,
                               interval=1000 / args.fps, blit=False)
anim.save(args.out, writer="ffmpeg", fps=args.fps, dpi=120)
print("wrote", args.out)
