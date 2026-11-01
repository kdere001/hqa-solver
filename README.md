# HQA Solver

A simulation of a hydrodynamic quantum analog: millimetre-sized droplets bouncing
on a vertically shaken bath, driven by the waves they create. The goal is to
observe droplet walkers, first with one droplet and then with several droplets
over a variable bottom.

Capstone project (Minerva CP193/CP194, 2026–2027) — Kaan Dere.

## Current status

The code simulates the surface waves and droplets bouncing on them, over flat and
variable-depth pools. After testing the alternatives, the model uses the
**adjoint method** for the droplet–surface contact and a **linear force law**.
The droplets bounce and the coupling conserves energy and momentum, but they do
not walk yet.

Variable-depth pools currently rely on precomputed mapping matrices. Generating
them with our own Schwarz–Christoffel mapping is in progress.

## The equations

The geometry is 2D `(x, z)`, with the surface described by its height $\eta(x,t)$
and velocity potential $\phi(x,t)$. In the frame of the shaken bath:

$$\partial_t\eta = \mathcal{D}[\phi] + 2\nu\,\partial_x^2\eta$$

$$\partial_t\phi = -g(t)\,\eta + \frac{\sigma}{\rho}\,\partial_x^2\eta + 2\nu\,\partial_x^2\phi - \frac{P}{\rho}$$

$$g(t) = g_0\left(1 + \gamma\sin\Omega t\right)$$

Here $\mathcal{D}$ is the Dirichlet-to-Neumann operator, which on a flat pool of
depth $H$ multiplies each Fourier mode by $|k|\tanh(|k|H)$.

A droplet at position $(x_d, z)$ with radius $R$ and mass $m$ reads the surface
through a Gaussian kernel $G_s$ and pushes back on it through the same kernel:

$$\delta = \int G_s(x-x_d)\,\eta\,\mathrm{d}x - (z-R), \qquad F_N = k\,\delta \quad (\delta>0)$$

$$m\ddot{z} = -m\,g(t) + F_N$$

$$m\ddot{x}_d = -F_N\int G_s(x-x_d)\,\eta_x\,\mathrm{d}x$$

$$P(x,t) = F_N\,G_s(x-x_d)$$

The droplet's height $z$ is called `y` in the code.

## Creating animations

`make_droplet_animation.py` runs one droplet on a flat pool and writes an `.mp4`
to `figures/`. It needs `ffmpeg`.

```bash
# still bath: the droplet loses its energy to the waves
python make_droplet_animation.py --mode real --nu 0.2 --shake 0 --vx0 0 --T 0.30 --out figures/still.mp4
```

```bash
# shaken at 0.80 of the Faraday threshold: the droplet keeps bouncing
python make_droplet_animation.py --mode real --nu 0.2 --shake 0.80 --vx0 0 --T 1.00 --out figures/shaken.mp4
```

```bash
# the same shaking, with an initial horizontal velocity
python make_droplet_animation.py --mode real --nu 0.2 --shake 0.80 --vx0 3 --T 1.00 --out figures/shaken_moving.mp4
```

`--shake` is the amplitude as a fraction of the Faraday threshold, `--vx0` is the
initial horizontal velocity in cm/s, and `--T` is the simulated time in seconds.

## Repository map

| Path | Purpose |
|------|---------|
| `HQA_v8.py` | Main solver |
| `HQA_runner_8.py`, `HQA_runner_8_flat.py`, `HQA_runner_8_drop.py` | Example runs: mapped pool, flat pool, single droplet |
| `test_droplet.py` | Validation tests for the droplet model |
| `make_droplet_animation.py` | Renders a bouncing-droplet animation |
| `ghost_method_experiment/` | Why the ghost surface method was abandoned |
| `force_law_experiment/` | Why the capped force law was abandoned |
| `sc_stripmap.py`, `sc_stripmap_progress.md` | Schwarz–Christoffel mapping work in progress |
| `HQA_Sanity_Checks.ipynb`, `SC_Mapping_Validation.ipynb` | Validation notebooks |
| `A1, A2, M, xi, xiN (.txt)` | Precomputed mapping matrices, required for mapped pools |

## Running

```bash
pip install numpy scipy matplotlib
python test_droplet.py
```

Each experiment folder has its own README with the commands to reproduce it.
