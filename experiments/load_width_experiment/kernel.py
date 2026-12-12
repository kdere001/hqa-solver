"""
Step 1: the single-impact wave response (memory kernel) of the linear model,
exact (numerical Floquet) and asymptotic.

(a) Floquet exponent sigma(k, Gam) = ln|mu_max(k)|/T, fit near its maximum:
        sigma ~ sigma0(Gam) - D(Gam) (k - k*)^2,   T_M = -1/sigma0
    and the law  T_M = T_d / (1 - Gam/Gam_F).
(b) Impulsive impact at drive phase phi (line load impulse J): long-time mode
    response at the strobe times t0 + n T_F,
        eta_hat(k, t0 + n T_F) -> -(J g_hat/rho) * mu^{2n} r_1(phi) l_2(phi)
    (r, l right/left Floquet vectors of the one-period monodromy at phase phi,
    l.r = 1).  A(phi) := -r_1 l_2 / rho is the kernel amplitude (cm per dyn s/cm).
(c) Finite contact window, exact: K_n(k) = int w(t) eta_hat_1(t + n T_F) dt,
    eta_hat_1 the response to ONE contact (unit impulse, unit g_hat), w the same
    contact profile normalised to unit integral (read weighted by the force).
    Strobed physical-space kernel
        1D: h_n(x) = (1/pi) int_0^inf cos(kx) g^2 K_n dk
        2D: h_n(r) = (1/2pi) int_0^inf k J0(kr) g^2 K_n dk
    vs the asymptotic forms (tau = n T_F)
        1D: (1/pi)    a g*^2 sqrt(pi/(D tau)) e^{sigma0 tau} cos(k* x) e^{-x^2/(4 D tau)}
        2D: (k*/2pi)  a g*^2 sqrt(pi/(D tau)) e^{sigma0 tau} J0(k* r)  e^{-r^2/(4 D tau)}
Outputs kernel.npz, kernel.png/pdf.
"""
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np                                                       # noqa: E402
from scipy.special import j0                                             # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import wtheory as W                                                      # noqa: E402

S_GAUSS = 0.046875


def floquet_table(fracs):
    k = np.linspace(10.5, 15.0, 901)
    rows = []
    for fr in fracs:
        s, mu = W.floquet_rate(k, fr * W.GAMMA_F_CONT)
        i = np.argmax(s)
        sel = slice(i - 15, i + 16)
        p = np.polyfit(k[sel] - k[i], s[sel], 2)
        rows.append((fr, s[i], k[i], -p[0]))
    return np.array(rows)


def floquet_vectors(kk, gam, phis, nT=800):
    """r_1 l_2 at each start phase phi for mode kk."""
    out = []
    for ph in phis:
        t0 = ph / W.OM
        M = W.Modes(np.array([kk]), np.array([0.0]), np.array([0.0]), gam, nT)
        z = np.zeros(1, complex)
        o = np.ones(1, complex)
        e1, p1 = M.integrate(o, z, 0.0, None, t0=t0, n=nT)
        e2, p2 = M.integrate(z, o, 0.0, None, t0=t0, n=nT)
        Mm = np.array([[e1[0], e2[0]], [p1[0], p2[0]]]).real
        ev, V = np.linalg.eig(Mm)
        j = np.argmax(np.abs(ev))
        r = V[:, j]
        evl, U = np.linalg.eig(Mm.T)
        jl = np.argmin(np.abs(evl - ev[j]))
        lv = U[:, jl] / (U[:, jl] @ r)
        out.append((ev[j].real, (r[0] * lv[1]).real))
    return np.array(out)


def single_window_K(k, gam, phi_on, tc, nmax, nT=400):
    """K_n(k), n = 0..nmax: response to ONE half-sine contact (unit impulse,
    onset at drive phase phi_on, duration tc), read with the same normalised
    weight at t + n T_F.  Time origin t0 = t_on (absolute drive time)."""
    M = W.Modes(k, 0 * k, np.ones_like(k), gam, nT)
    dt = M.dt
    nF = 2 * nT
    t_on = phi_on / W.OM
    amp = np.pi / (2 * tc)                      # unit impulse

    def q1(t):
        s = np.asarray(t) - t_on
        return np.where((s >= 0) & (s < tc), amp * np.sin(np.pi * np.clip(s, 0, tc) / tc), 0.0)
    ss = np.arange(nF + 1) * dt
    w = q1(t_on + ss)
    w = w / np.trapz(w, ss)
    K = np.zeros((nmax + 1, k.size))
    e = np.zeros(k.size, complex)
    p = np.zeros(k.size, complex)
    for n in range(nmax + 1):
        buf = {0: e.real.copy()}

        def obs(i, t, ee, pp):
            buf[i] = ee.real.copy()
        e, p = M.integrate(e, p, 0.0, q1 if n == 0 else None,
                           t0=t_on + n * W.TF, n=nF, observe=obs)
        arr = np.array([buf[i] for i in range(nF + 1)])
        K[n] = np.trapz(w[:, None] * arr, ss, axis=0)
    return K


def main():
    fracs = np.array([0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99])
    ft = floquet_table(fracs)
    TM = -1 / ft[:, 1]
    Td = np.mean(TM * (1 - fracs))
    print("Gam/GF  sigma0   k*     D(cm^2/s)  T_M(ms) T_M/T_F  (1-G/GF) T_M (ms)")
    for (fr, s0, ks, D), tm in zip(ft, TM):
        print(f"{fr:5.2f} {s0:8.3f} {ks:7.3f} {D:8.3f} {tm*1e3:8.2f} {tm/W.TF:6.2f} "
              f"{(1-fr)*tm*1e3:7.2f}")
    print(f"T_d = {Td*1e3:.2f} ms = {Td/W.TF:.3f} T_F")

    phis = np.linspace(0, 2 * np.pi, 73)
    fv = {}
    for fr in (0.7, 0.9):
        fv[fr] = floquet_vectors(W.KC, fr * W.GAMMA_F_CONT, phis)
    # A(phi) = -r1 l2 / rho  (kernel amplitude per unit impulse, at k*)
    A_imp = {fr: -fv[fr][:, 1] / W.RHO for fr in fv}

    # finite-window kernels
    k, wk = W.kgrid(kmax=120.0, n_core=900, n_out=500)
    cases = {"prescribed_phi0_T2": (0.0, W.T / 2), "free_phi4.9_4.5ms": (4.9, 4.5e-3),
             "free_phi1.9_4.5ms": (1.9, 4.5e-3)}
    Kres = {}
    nmax = 30
    for fr in (0.7, 0.9):
        for nm, (ph, tc) in cases.items():
            K = single_window_K(k, fr * W.GAMMA_F_CONT, ph, tc, nmax)
            Kres[(fr, nm)] = K
            i = np.argmin(np.abs(k - W.KC))
            ratio = K[nmax, i] / K[nmax - 1, i]
            s0 = ft[np.argmin(np.abs(fracs - fr)), 1]
            a_eff = K[10, i] / np.exp(s0 * 10 * W.TF)
            print(f"[{fr} {nm}] K_n(k*) ratio -> {ratio:.5f}  (Floquet e^(s0 T_F) = "
                  f"{np.exp(s0 * W.TF):.5f});  a_eff(k*) = {a_eff:+.4e}; "
                  f"K_0..3 = {K[0, i]:+.3e} {K[1, i]:+.3e} {K[2, i]:+.3e} {K[3, i]:+.3e}")
    np.savez(os.path.join(_HERE, "kernel.npz"), fracs=fracs, ftable=ft, Td=Td,
             phis=phis, A07=A_imp[0.7], A09=A_imp[0.9], mu07=fv[0.7][:, 0],
             k=k, wk=wk, **{f"K_{fr}_{nm}": v for (fr, nm), v in Kres.items()})
    plot()


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(os.path.join(_HERE, "kernel.npz"))
    k, wk, ft, fracs = d["k"], d["wk"], d["ftable"], d["fracs"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    # (a) T_M
    a = ax[0, 0]
    TM = -1 / ft[:, 1]
    a.plot(fracs, TM / W.TF, "o-", label="exact Floquet $T_M/T_F$")
    a.plot(fracs, float(d["Td"]) / (1 - fracs) / W.TF, "--",
           label=f"$T_d/(1-\\Gamma/\\Gamma_F)$, $T_d$={float(d['Td'])*1e3:.1f} ms")
    a.set_yscale("log")
    a.set_xlabel(r"$\Gamma/\Gamma_F$")
    a.set_ylabel(r"memory $T_M/T_F$")
    a.legend(fontsize=8)
    a.set_title("(a) memory time")
    # (b) A(phi)
    a = ax[0, 1]
    a.plot(d["phis"], d["A07"], label=r"0.7 $\Gamma_F$")
    a.plot(d["phis"], d["A09"], label=r"0.9 $\Gamma_F$")
    a.axhline(0, color="k", lw=0.5)
    a.set_xlabel(r"impulse drive phase $\phi$ (rad), $g=g_0(1+\Gamma\sin\phi)$")
    a.set_ylabel(r"$A(\phi)=-r_1\ell_2/\rho$ at $k^*$")
    a.legend(fontsize=8)
    a.set_title("(b) impulsive kernel amplitude vs phase")
    # (c) 1D strobed kernel: exact vs asymptotic, 0.9 GF, prescribed
    fr = 0.9
    j = np.argmin(np.abs(fracs - fr))
    s0, ks, D = ft[j, 1], ft[j, 2], ft[j, 3]
    K = d[f"K_{fr}_prescribed_phi0_T2"]
    g2 = W.g_tophat1d(k, W.R) ** 2
    i = np.argmin(np.abs(k - W.KC))
    x = np.linspace(0, 4, 800)
    a = ax[1, 0]
    b = ax[1, 1]
    for n, c in zip((2, 6, 14), ("C0", "C1", "C2")):
        tau = n * W.TF
        aeff = K[n, i] / np.exp(s0 * tau) / np.sqrt(np.pi / (D * tau)) * np.sqrt(np.pi / (D * tau))
        h1 = (1 / np.pi) * (np.cos(np.outer(x, k)) * (g2 * K[n] * wk)).sum(1)
        a_n = K[20, i] / np.exp(s0 * 20 * W.TF)
        g2s = W.g_tophat1d(ks, W.R) ** 2
        # a is the per-mode amplitude at k*: K_n(k*) ~ a e^{s0 tau}
        h1a = (1 / np.pi) * a_n * g2s * np.sqrt(np.pi / (D * tau)) * np.exp(s0 * tau) \
            * np.cos(ks * x) * np.exp(-x ** 2 / (4 * D * tau))
        a.plot(x, h1, c, label=f"exact, n={n}")
        a.plot(x, h1a, c + "--", lw=0.8)
        h2 = (1 / (2 * np.pi)) * (j0(np.outer(x, k)) * (k * g2 * K[n] * wk)).sum(1)
        h2a = (ks / (2 * np.pi)) * a_n * g2s * np.sqrt(np.pi / (D * tau)) * np.exp(s0 * tau) \
            * j0(ks * x) * np.exp(-x ** 2 / (4 * D * tau))
        b.plot(x, h2, c, label=f"exact, n={n}")
        b.plot(x, h2a, c + "--", lw=0.8)
    a.set_title(r"(c) 1D strobed kernel $h_n(x)$ (per unit line impulse), 0.9$\Gamma_F$"
                "\n prescribed pulse; dashed = Gaussian-Floquet asymptote", fontsize=9)
    b.set_title(r"(d) 2D strobed kernel $h_n(r)$ (per unit point impulse), 0.9$\Gamma_F$",
                fontsize=9)
    for z in (a, b):
        z.set_xlabel("distance (cm)")
        z.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(_HERE, f"kernel.{ext}"), dpi=130)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot()
    else:
        main()
