"""
Validation ladder for the single-droplet contact model (flat pool).

Run:  python test_droplet.py
"""
import numpy as np
from HQA_v8 import (PhysicalParams, InitialConditions, WaveSimulation,
                    DropSystem, ContactModel, PressureKernel, Simulation,
                    ComputationalParams, create_flat_pool, spectral_derivative)

L, H, N = 6.0, 0.5, 256
DX, DT = L / N, 1e-3 * (L / N)
R, RHO_D = 0.04, 0.95
M = RHO_D * np.pi * R ** 2

PASS = []


def check(name, ok, detail=""):
    PASS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")


def build(mode="ghost", t_c=3e-3, c=0.0, eta0=None, phi0=None,
          y0=None, vy0=0.0, x0=0.0, vx0=0.0, nu=0.0, gamma=0.0, sigma=None):
    pool = create_flat_pool(L, H)
    phys = PhysicalParams(sigma=70.0, rho=1.0, nu=nu, g0=981.0,
                          gamma=gamma, Omega=2 * np.pi * 80)
    X_s = np.arange(-L / 2, L / 2, DX)
    IC = InitialConditions(np.zeros(N) if eta0 is None else eta0.copy(),
                           np.zeros(N) if phi0 is None else phi0.copy())
    wave = WaveSimulation(pool=pool, physical=phys, N=N, init=IC)
    k_probe = PressureKernel(X_s, L, DX, max(R, 1.5 * DX))
    m_a = k_probe.added_mass(pool, phys.rho)
    drops = DropSystem(model=ContactModel.from_contact_time(
        t_c, M, m_a, c=c, mode=mode, kernel_sigma=sigma))
    drops.add_drop(x0, R + 0.02 if y0 is None else y0, vx0, vy0,
                   radius=R, density=RHO_D)
    drops.bind(wave)
    return wave, drops, m_a


def run(wave, drops, n, collect=None):
    comp = ComputationalParams(N=N, T=n * DT, save_every=1)
    sim = Simulation(wave=wave, drops=drops, comp=comp)
    drops.update_forces(wave)
    out = []
    for _ in range(n):
        sim.step()
        if collect:
            out.append(collect(sim))
    return sim, out


# --------------------------------------------------------------------------
print("\nTest 1 - kernel: normalization, adjointness, gradient identity")
X_s = np.arange(-L / 2, L / 2, DX)
ker = PressureKernel(X_s, L, DX, 2 * DX)
worst_norm = worst_const = 0.0
for xd in (0.0, DX / 2, 0.37, L / 2 - 1e-3, -L / 2 + 1e-3):
    w = ker.weights(xd)
    worst_norm = max(worst_norm, abs(w.sum() * DX - 1))
    worst_const = max(worst_const, abs(ker.read(w, np.full(N, 3.0)) - 3.0))
check("sum(w)*dx == 1", worst_norm < 1e-14, f"max err {worst_norm:.2e}")
check("reads a constant exactly", worst_const < 1e-14, f"max err {worst_const:.2e}")

f = np.exp(-2 * (X_s + 0.6) ** 2) + 0.3 * np.sin(4 * np.pi * X_s / L)
w = ker.weights(0.37)
adj = abs(DX * np.sum(ker.spread(w, 2.5) * f) - 2.5 * ker.read(w, f))
check("spread/read are exact adjoints", adj < 1e-13, f"err {adj:.2e}")
h = 1e-5
num = (ker.read(ker.weights(0.37 + h), f) - ker.read(ker.weights(0.37 - h), f)) / (2 * h)
ana = ker.read(w, spectral_derivative(f, L))
check("d/dx_d read(f) == read(f_x)", abs(num - ana) / abs(ana) < 1e-7,
      f"rel {abs(num-ana)/abs(ana):.2e}")

# --------------------------------------------------------------------------
print("\nTest 2 - added mass and the contact-time prediction")
pool = create_flat_pool(L, H)
m_a = ker.added_mass(pool, 1.0)
closed = 2 * np.pi * 1.0 * (2 * DX) ** 2
check("m_a matches deep-water 2*pi*rho*s^2", abs(m_a - closed) / closed < 0.02,
      f"discrete {m_a:.4e} vs closed {closed:.4e}")
_, _, ma_def = build()
mu = M * ma_def / (M + ma_def)
print(f"    default kernel: m={M:.4e}  m_a={ma_def:.4e} ({ma_def/M:.2f} m)  mu={mu:.4e} ({mu/M:.3f} m)")

# --------------------------------------------------------------------------
print("\nTest 3 - static equilibrium (frozen fluid)")
wave, drops, _ = build()
k = drops.model.k
d = drops.drops[0]
d.y = R - M * 981.0 / k          # spring compressed by exactly the weight
d.vy = 0.0
drops.update_forces(wave)
comp = ComputationalParams(N=N, T=2000 * DT, save_every=1)
sim = Simulation(wave=wave, drops=drops, comp=comp)
for _ in range(2000):            # freeze the fluid: kick/drift the drop only
    g = wave.g_of_t()
    drops.kick(DT / 2, g); drops.drift(DT)
    drops.update_forces(wave); drops.kick(DT / 2, g)
check("delta == m*g/k", abs(d.delta - M * 981.0 / k) < 1e-12,
      f"delta={d.delta:.6e} expected {M*981.0/k:.6e}")
check("stays at rest", abs(d.vy) < 1e-9, f"|vy|={abs(d.vy):.2e}")

# --------------------------------------------------------------------------
print("\nTest 4 - added mass: contact time runs on the REDUCED mass")
# Clean experiment: gravity off (no static offset), small impact speed, and a
# contact SHORT compared with the time waves need to leave the footprint,
# s/c_min = 1.75 ms.  Outside that window radiation dominates and the simple
# reduced-mass formula stops applying (see Test 4b).
def contact_time(coupled, k, v=1.0):
    pool = create_flat_pool(L, H)
    ph = PhysicalParams(sigma=70., rho=1., nu=0., g0=0.0, gamma=0., Omega=0.)
    wv = WaveSimulation(pool=pool, physical=ph, N=N,
                        init=InitialConditions(np.zeros(N), np.zeros(N)))
    ds = DropSystem(model=ContactModel(k=k, mode="real"))
    ds.add_drop(0., R + 1e-4, 0., -v, radius=R, density=RHO_D)
    ds.bind(wv); ds.update_forces(wv)
    # record delta(t) and find the two zero crossings by linear interpolation --
    # contact edges land between steps, and at ~25 steps per contact the
    # step-quantized duration is otherwise wrong by several percent.
    ts, ds_hist = [], []
    seen = False
    for _ in range(60000):
        g = wv.g_of_t()
        wv.kick(DT/2, ds.pressure if coupled else None); ds.kick(DT/2, g)
        wv.drift(DT); ds.drift(DT)
        ds.update_forces(wv)
        wv.kick(DT/2, ds.pressure if coupled else None); ds.kick(DT/2, g)
        ts.append(wv.t); ds_hist.append(ds.drops[0].delta)
        if ds.drops[0].delta > 0: seen = True
        elif seen: break
    t = np.array(ts); dl = np.array(ds_hist)
    idx = np.where(np.diff(np.sign(dl)))[0]
    if len(idx) < 2: return None, ds.added_mass
    def cross(i):
        return t[i] + (t[i+1]-t[i]) * (-dl[i]) / (dl[i+1]-dl[i])
    return cross(idx[-1]) - cross(idx[0]), ds.added_mass

for t_target in (0.5e-3, 1.0e-3):
    ma = ker.added_mass(create_flat_pool(L, H), 1.0)
    mu = M * ma / (M + ma)
    k = mu * (np.pi / t_target) ** 2
    tf, _ = contact_time(False, k)
    tc, _ = contact_time(True, k)
    pf, pc = np.pi*np.sqrt(M/k), np.pi*np.sqrt(mu/k)
    check(f"frozen fluid: t_c = pi*sqrt(m/k)  (target {t_target*1e3:.1f} ms)",
          abs(tf - pf)/pf < 0.02, f"{tf*1e3:.3f} vs {pf*1e3:.3f} ms")
    check(f"coupled: t_c = pi*sqrt(mu/k)      (target {t_target*1e3:.1f} ms)",
          abs(tc - pc)/pc < 0.05, f"{tc*1e3:.3f} vs {pc*1e3:.3f} ms")

print("\nTest 4b - validity window of the added-mass model")
for t_target in (2.0e-3, 3.0e-3):
    ma = ker.added_mass(create_flat_pool(L, H), 1.0)
    mu = M * ma / (M + ma); k = mu * (np.pi / t_target) ** 2
    tc, _ = contact_time(True, k)
    print(f"    t_c target {t_target*1e3:.0f} ms -> measured {tc*1e3:.3f} ms "
          f"({100*abs(tc-t_target)/t_target:.0f}% off; wave-escape time s/c_min = 1.75 ms)")

print("\nTest 5 - horizontal symmetry: vx must stay at round-off")
for x0, tag in ((0.0, "on-grid"), (DX / 2, "half-cell")):
    wave, drops, _ = build(x0=x0, y0=R + 0.01)
    sim, _ = run(wave, drops, 6000)
    check(f"vx == 0 ({tag})", abs(drops.drops[0].vx) < 1e-14,
          f"|vx|={abs(drops.drops[0].vx):.2e}")

# --------------------------------------------------------------------------
print("\nTest 6 - volume: mean(eta) exactly conserved under droplet pressure")
wave, drops, _ = build(y0=R + 0.01)
m0 = wave.eta.mean()
sim, hist = run(wave, drops, 8000, collect=lambda s: s.wave.eta.mean())
drift = np.abs(np.array(hist) - m0).max()
check("mean(eta) constant", drift < 1e-15, f"max drift {drift:.2e}")

# --------------------------------------------------------------------------
print("\nTest 7 - gradient drive: droplet must accelerate downhill")
A = 0.01
eta0 = A * np.sin(2 * np.pi * X_s / L)
wave, drops, _ = build(eta0=eta0, y0=R - 1e-3, x0=0.0)
drops.update_forces(wave)
d = drops.drops[0]
ax = -d.F_N * d.slope / d.mass
kk = 2 * np.pi / L
s_ker = drops.kernel.s
pred = A * kk * np.exp(-0.5 * kk ** 2 * s_ker ** 2)   # kernel filters the gradient
check("slope == Gaussian-filtered A*k", abs(d.slope - pred) / pred < 1e-12,
      f"read {d.slope:.9e} vs filtered {pred:.9e} (unfiltered {A*kk:.9e})")
check("accelerates downhill (-x)", ax < 0, f"ax={ax:.4f} cm/s^2")

# --------------------------------------------------------------------------
print("\nTest 8 - energy budget: real vs ghost, FIRST bounce")
# Normalising by the initial impact KE is wrong for ghost mode, because each
# ghost bounce is more energetic than the last.  Measure the first contact only,
# against the kinetic energy the droplet actually arrives with.
for mode in ("real", "ghost"):
    wave, drops, ma = build(mode=mode, y0=R + 0.02)
    sim, hist = run(wave, drops, 20000,
                    collect=lambda s: (s.energy()["total"],
                                       s.drops.drops[0].contact,
                                       s.drops.drops[0].vy))
    e = np.array([h[0] for h in hist])
    con = np.array([h[1] for h in hist])
    vy = np.array([h[2] for h in hist])
    i0 = int(con.argmax())                       # first contact
    i1 = i0 + int((~con[i0:]).argmax())          # its release
    ke_imp = 0.5 * M * vy[i0 - 1] ** 2
    leak = (e[i1] - e[i0 - 1]) / ke_imp
    total = (e[-1] - e[0]) / (0.5 * M * vy[i0 - 1] ** 2)
    bounces = int(np.sum(con[1:] & ~con[:-1]))
    print(f"    [{mode:5s}] first-bounce dE/KE_impact = {leak:+7.3f}"
          f"   |  {bounces:3d} bounces, cumulative {total:+8.2f} x KE_impact")
    if mode == "real":
        check("real mode: first bounce conserves energy", abs(leak) < 0.02,
              f"{leak:+.4f}")
        check("real mode: no secular drift over the whole run", abs(total) < 0.05,
              f"{total:+.4f}")
    else:
        pred = 4 * M / ma
        check("ghost mode injects ~4m/m_a per bounce",
              leak > 0 and 0.5 * pred < leak < 2.0 * pred,
              f"{leak:+.3f} vs theory 4m/m_a = {pred:.3f}")
        print(f"    -> ghost mode is NOT energy neutral: it pumps the wave field "
              f"every impact,\n       without bound.  See README / plan.")

print("\n" + "=" * 62)
print(f"{sum(PASS)}/{len(PASS)} checks passed")
print("=" * 62)
