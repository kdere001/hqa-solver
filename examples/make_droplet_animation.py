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
from matplotlib.patches import Ellipse

import os
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, _ROOT)
from HQA import (PhysicalParams, ComputationalParams, InitialConditions,
                    WaveSimulation, DropSystem, ContactModel, PressureKernel,
                    Simulation, create_flat_pool, faraday_threshold)

p = argparse.ArgumentParser()
p.add_argument("--mode", default="hybrid", choices=["hybrid", "real", "ghost"])
p.add_argument("--shake", type=float, default=0.80,
               help="gamma / gamma_Faraday. Below 1 the bath's free waves decay "
                    "but the droplet's own wave survives. 0 = still bath.")
p.add_argument("--drive-hz", type=float, default=80.0)
p.add_argument("--nu", type=float, default=0.02)
p.add_argument("--vx0", type=float, default=3.0,
               help="initial horizontal velocity [cm/s]")
p.add_argument("--h0", type=float, default=0.10,
               help="release height above the undisturbed surface [cm]")
p.add_argument("--out", default=None,
               help="output file; defaults to figures/droplet_bounce_<mode>.mp4")
p.add_argument("--T", type=float, default=None)
p.add_argument("--fps", type=int, default=30)
p.add_argument("--save-every", type=int, default=12)
args = p.parse_args()

if args.T is None:
    args.T = 1.0 if args.shake else 0.15
if args.out is None:
    # generated media lives in figures/, which .gitignore already keeps out
    os.makedirs("figures", exist_ok=True)
    tag = f"shaken{args.shake:g}" if args.shake else "still"
    if args.vx0:
        tag += f"_vx{args.vx0:g}"
    if args.h0 != 0.10:
        tag += f"_h{args.h0*1e4:.0f}um"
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
drops.add_drop(0.0, R + args.h0, args.vx0, 0.0, radius=R, density=RHO_D)

comp = ComputationalParams(N=N, T=args.T, save_every=args.save_every)
res = Simulation(wave=wave, drops=drops, comp=comp).run()

traj = np.array([f[0] for f in res.drop_states])
x_d, y_d, vx, vy, contact, delta, F_N = traj.T
# the stored x is wrapped into [-L/2, L/2); undo that for the trace
jump = np.diff(x_d)
x_un = x_d.copy()
x_un[1:] -= L * np.cumsum(np.where(jump > L/2, 1, np.where(jump < -L/2, -1, 0)))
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
fig = plt.figure(figsize=(13, 10.5))
gs = fig.add_gridspec(4, 1, height_ratios=[2.7, 1.7, 1.8, 1.8], hspace=0.55)
ax1, ax2, ax3, ax4 = (fig.add_subplot(gs[i]) for i in range(4))

NEAR = 0.40
ylo = min(-0.045, res.surfaces.min() - 0.01)
yhi = max(0.075, y_d.max() + R + 0.01)

# periodic tiling so the tracking window can straddle the box edge
X3 = np.concatenate([res.X_s - L, res.X_s, res.X_s + L])

# panel 1: near field, TRACKING the droplet, true aspect ratio
ax1.set_ylim(ylo, yhi)
ax1.set_aspect("equal", "box")
ax1.set_ylabel("z [cm]"); ax1.grid(alpha=0.25)
surf1, = ax1.plot([], [], color="tab:blue", lw=2)
fill1 = [None]
blob = plt.Circle((0, 0), R, color="red", zorder=5)
ax1.add_patch(blob)
title1 = ax1.set_title("")

# panel 2: full domain, vertically exaggerated
amp = max(np.abs(eta_um).max(), 1e-3)
R_um = R * 1e4
# Room for the droplet at true vertical scale: the waves live in the lower
# part of the panel and the droplet (2R = 800 um tall) is drawn against the
# same axis, so its size and height are directly comparable to the wave
# amplitude.  It leaves the top of the frame on the higher bounces.
ax2.set_xlim(-L / 2, L / 2)
ax2.set_ylim(-max(1.6 * amp, 0.9 * R_um), max(1.6 * amp, 0.9 * R_um) + 2.4 * R_um)
ax2.set_xlabel("x [cm]"); ax2.set_ylabel(r"$\eta$ [$\mu$m]")
ax2.grid(alpha=0.25)
ax2.set_title("full domain — vertical scale exaggerated; droplet drawn to the "
              "same vertical scale as the waves", fontsize=10)
surf2, = ax2.plot([], [], color="tab:blue", lw=1.3)
# The droplet is drawn to the SAME scale as the waves here: 2R wide in x (cm)
# and 2R tall in y (um).  On an axis scaled to a ~100 um wave that makes an
# 800 um droplet taller than the frame, so it leaves the top of the panel
# whenever it bounces -- which is the honest comparison, and it stays narrow
# in x (0.08 cm out of 6) so it never hides the wave field.
blob2 = Ellipse((0, 0), width=2 * R, height=2 * R * 1e4,
                color="red", zorder=5)
ax2.add_patch(blob2)
ax2.set_clip_on(True)
win2 = ax2.axvspan(0, 0, color="0.85", zorder=0)

# panel 3: vertical traces
ax3.plot(t_ms, south, color="tab:blue", lw=1.2)
ax3.axhline(0, ls="--", lw=0.8, color="k")
ax3.set_ylabel(r"south pole [$\mu$m]", color="tab:blue")
ax3.tick_params(axis="y", labelcolor="tab:blue"); ax3.grid(alpha=0.25)
ax3.set_xlim(t_ms[0], t_ms[-1]); ax3.set_xticklabels([])
ax3b = ax3.twinx()
ax3b.plot(t_ms, F_N / weight, color="tab:orange", lw=1.0, alpha=0.8)
ax3b.set_ylabel(r"$F_N / mg$", color="tab:orange")
ax3b.tick_params(axis="y", labelcolor="tab:orange")
cur3 = ax3.axvline(t_ms[0], color="k", lw=1.2)

# panel 4: horizontal traces -- the wave field braking the droplet
ax4.plot(t_ms, x_un, color="tab:green", lw=1.4)
ax4.set_ylabel("x [cm]", color="tab:green"); ax4.set_xlabel("t [ms]")
ax4.tick_params(axis="y", labelcolor="tab:green"); ax4.grid(alpha=0.25)
ax4.set_xlim(t_ms[0], t_ms[-1])
ax4b = ax4.twinx()
ax4b.plot(t_ms, vx, color="tab:purple", lw=1.1, alpha=0.85)
ax4b.axhline(0, ls="--", lw=0.8, color="tab:purple", alpha=0.5)
ax4b.set_ylabel(r"$v_x$ [cm/s]", color="tab:purple")
ax4b.tick_params(axis="y", labelcolor="tab:purple")
cur4 = ax4.axvline(t_ms[0], color="k", lw=1.2)

shake_txt = (f"bath shaken at {phys.gamma:.2f}g, {args.shake:.2f}× Faraday "
             f"threshold (subcritical)" if args.shake else "still bath")
launch_txt = (f"released {args.h0*1e4:.0f} µm up with $v_x$ = {args.vx0:g} cm/s"
              if args.vx0 else f"released {args.h0*1e4:.0f} µm up")
fig.suptitle(f"Bouncing droplet — {shake_txt}\n"
             f"{launch_txt}   ·   {slowdown:.0f}× slow motion", fontsize=11)


def update(i):
    e3 = np.tile(res.surfaces[i], 3)
    xc = x_d[i]
    ax1.set_xlim(xc - NEAR, xc + NEAR)
    surf1.set_data(X3, e3)
    if fill1[0] is not None:
        fill1[0].remove()
    fill1[0] = ax1.fill_between(X3, ylo, e3, color="lightblue", alpha=0.55)
    blob.center = (xc, y_d[i])
    blob.set_color("orangered" if contact[i] else "red")

    surf2.set_data(res.X_s, eta_um[i])
    blob2.set_center((xc, y_d[i] * 1e4))
    blob2.set_color("orangered" if contact[i] else "red")
    win2.set_xy([[xc - NEAR, 0], [xc - NEAR, 1], [xc + NEAR, 1],
                 [xc + NEAR, 0], [xc - NEAR, 0]])

    cur3.set_xdata([t_ms[i], t_ms[i]])
    cur4.set_xdata([t_ms[i], t_ms[i]])
    state = "CONTACT" if contact[i] else "flight"
    title1.set_text(f"t = {t_ms[i]:6.1f} ms   {state}   "
                    f"δ = {delta[i]*1e4:+6.1f} µm   "
                    f"$F_N/mg$ = {F_N[i]/weight:5.2f}   "
                    f"$v_x$ = {vx[i]:+5.2f} cm/s")
    return surf1, blob, surf2, blob2, cur3, cur4, title1


anim = animation.FuncAnimation(fig, update, frames=n,
                               interval=1000 / args.fps, blit=False)
anim.save(args.out, writer="ffmpeg", fps=args.fps, dpi=120)
print("wrote", args.out)
