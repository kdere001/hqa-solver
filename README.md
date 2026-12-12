# HQA Solver

[![Two freely bouncing droplets trapped in a three-cavity pool](docs/reference_run.gif)](https://drive.google.com/file/d/1uBPFxA_s6J_rnXzoibZ6EX599Dv2UUQh/view?usp=sharing)

*Two freely bouncing droplets, one in each side cavity, over 60 s of simulation (click for the full video, real time).
Top left: the pool with the surface exaggerated. Bottom left: the surface once per Faraday period, droplet paths in bold.
Right top: horizontal phase space, distance from the cavity centre against the horizontal velocity averaged over
each Faraday period. Right bottom: vertical phase space of each droplet in the lab frame (not averaged, since each loop
is one bounce): the last second faint, the latest bounce bold.*

A simulation of a hydrodynamic quantum analogue: millimetre-sized droplets bouncing on a vertically shaken bath,
guided by the waves they make. Existing models of several droplets prescribe the bounce and make every droplet
hit the bath at the same moment. Here each droplet bounces freely, so one droplet can be pushing on the surface
while another is in the air. The question this code is built for is what two such droplets do when they only
talk through the shared wave field: lock in phase, lock in anti-phase, drift, or slip.

Capstone project (Minerva CP193/CP194, 2026–2027), Kaan Dere. Advisor: Prof. Carlos Antonio Galeano-Rios.

## Status

The model is complete and the experimental regime is found: at 0.94 of the Faraday threshold, two freely
bouncing droplets keep bouncing, walk, and stay trapped in their own cavities (the video above). The next step
is the parameter sweep over initial phase difference, droplet separation and forcing strength.

A paper on the method is in preparation.

## The model

The bath is a one-dimensional layer of fluid in the `(x, z)` plane above a variable bottom, seen in the frame
of the shaking container, where the shaking appears as a gravity that changes in time:

$$g(t) = g_0\,(1 + \Gamma\sin\Omega t)$$

The surface height $\eta(x,t)$ and surface potential $\phi(x,t)$ follow the linearised weakly viscous equations:

$$\partial_t\eta = \mathcal{D}[\phi] + 2\nu\,\partial_x^2\eta$$

$$\partial_t\phi = -g(t)\,\eta + \frac{\sigma}{\rho}\,\partial_x^2\eta + 2\nu\,\partial_x^2\phi - \frac{P}{\rho}$$

The bottom enters only through the Dirichlet-to-Neumann operator $\mathcal{D}$. The pool is mapped conformally
onto a flat strip, and $\mathcal{D}$ is built from the energy on that strip (a Galerkin construction), which keeps
it symmetric and positive so that the bath conserves energy.

Droplet $i$ has horizontal position $x_i$ and centre height $z_i$. It reads the surface through a narrow
Gaussian $G$ and is in contact when its bottom is below that local height:

$$\delta_i = \int G(x-x_i)\,\eta\,\mathrm{d}x - (z_i - R)$$

During contact a linear spring with a dashpot pushes it up, and the same force presses on the bath:

$$F_N = \max(k\,\delta + c\,\dot\delta,\ 0), \qquad P(x,t) = \sum_i F_N(\delta_i)\,G(x - x_i)$$

$$m\ddot{x}_i = -F_N\langle\eta_x\rangle_i - C\sqrt{\rho R/\sigma}\,F_N\,\dot{x}_i - D_a\dot{x}_i,
\qquad m\ddot{z}_i = -m\,g(t) + F_N - D_a\dot{z}_i$$

All three forces come from one potential energy term added to the Hamiltonian of the bath, so the
coupling conserves energy and momentum. The droplet mass $m$ is its real mass spread over the load width
$W_{eq} = 4/k_* \approx 0.64\,\lambda_F$, which gives a one-dimensional bath the walking threshold of a two-dimensional one.

> In the code the droplet's height $z$ is called `y`.

### Parameters

| Symbol | Meaning | Value |
|---|---|---|
| $R$, $\rho$, $\sigma$, $\nu$ | droplet radius, density, surface tension, viscosity (silicone oil) | 0.035 cm, 0.949 g/cm³, 20.6 dyn/cm, 0.16 cm²/s |
| $f$ | drive frequency | 80 Hz |
| $\Gamma$ | drive amplitude | 0.94 $\Gamma_F$ ($\Gamma_F$ = 5.42 for this pool) |
| $t_c$ | contact time (sets $k$) | 4.9 ms |
| $\zeta$ | damping ratio (sets $c$) | 0.2 |
| $C$ | contact drag | 0.10 |
| $L$, $N$, $\Delta t$ | domain, grid points, time step | 8 cm, 256, $T_F/800$ |

## Getting started

```bash
pip install -r requirements.txt      # numpy, scipy, matplotlib; ffmpeg is needed for videos
python test_droplet.py               # validation tests
```

Reproduce the run in the video (two droplets, 60 s, then the animation):

```bash
python experiments/two_droplet_experiment/run_cases.py long A
python experiments/two_droplet_experiment/anim_reference.py
```

## Repository map

| Path | Purpose |
|---|---|
| `HQA.py` | the solver: bath, droplets, time stepping |
| `A1.txt`, `A2.txt`, `M.txt`, `xi.txt`, `xiN.txt` | conformal-map matrices of the three-cavity pool (inputs) |
| `test_droplet.py` | validation tests |
| `examples/` | small runs: flat pool, mapped pool, one droplet, a bouncing-droplet animation |
| `mapping/` | our own Schwarz–Christoffel mapping (in progress) |
| `common/` | helpers shared by the experiments (pool geometry, bounce classifier) |
| `experiments/` | one folder per question, listed below |
| `EXPERIMENT_LOG.md` | every experiment I ran, including the ones not published here |

## Experiments

Each folder has a README with the question, the answer, how to run it and the figure it makes.
Simulation data is not stored; every README gives the command that regenerates it.

| Folder | Question | Answer |
|---|---|---|
| `ghost_method_experiment/` | Can a "ghost" copy of the surface without the droplet give the contact depth and slope? | No: it does not conserve energy or momentum, and gets messy with several droplets. |
| `force_law_experiment/` | Is a capped nonlinear force law better than a linear spring? | No: its static balance is unstable and it loses the droplet; the linear spring always catches it. |
| `dton_scheme_experiment/` | How should the Dirichlet-to-Neumann operator be discretised on the mapped pool? | From the energy (Galerkin): the step-by-step version is asymmetric and gains energy. |
| `load_width_experiment/` | Over what width should a 3D droplet's force be spread on a 1D bath? | $W_{eq} = 4/k_*$, from the exact walking state in 1D and 2D. |
| `contact_parameters_experiment/` | What contact time does a droplet on this bath have? | 4.9 ms, from its static compliance; the oscillation-mode estimate is far too stiff. |
| `nachbin_validation_experiment/` | Does the solver reproduce Nachbin's prescribed-bounce results? | Yes, once the contact is delayed by about a fifth of a drive period; his pair comes out right in kind but 4× too large, and its locked phase depends on the start. |
| `trapped_walker_experiment/` | Where does one free droplet bounce, walk and stay trapped? | 0.94 $\Gamma_F$, $\zeta$ = 0.2, $C$ = 0.10; 27 of 27 robustness runs stay trapped. |
| `two_droplet_experiment/` | What do two free droplets do together? | At the trapped-walker regime both keep bouncing, walk and stay trapped (the video); the phase sweep is next. |

## License

No license yet: the code is public to read, but all rights are reserved.
