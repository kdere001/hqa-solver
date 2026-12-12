"""
Figures for the DtoN-scheme comparison, built from the .npz files the
measurement scripts write.  Re-plotting needs no re-run.

  fig_operator   E0.  What the two matrices ARE: positivity of the symmetric
                 part, the bath frequencies each one implies (a complex
                 frequency is a growing mode), the uniform 2.5% energy-form
                 offset and the stored-metric rescaling that removes it,
                 accuracy against the exact flat-bottom operator, volume
                 conservation (column sums), and where the mirror defect lives.

  fig_energy     E1 + E2 + the symmetric-state anomaly.  Energy and volume at
                 gamma = nu = 0, at several dt, so "converges with dt" and
                 "does not" are visible as curves rather than endpoints.

  fig_dynamics   E4.  One shaken droplet: statistics per scheme, each with its
                 own dt -> dt/2 spread, so a scheme effect has to stand out of
                 a band that carries no physics.

Run:  python experiments/dton_scheme_experiment/operator_audit.py
      python experiments/dton_scheme_experiment/energy_tests.py --all
      python experiments/dton_scheme_experiment/threshold.py
      python experiments/dton_scheme_experiment/dynamics.py --T 10
      python experiments/dton_scheme_experiment/plot_dton_schemes.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

_HERE = os.path.dirname(os.path.abspath(__file__))

SCHEMES = ("galerkin", "nachbin")
COL = {"galerkin": "tab:blue", "nachbin": "tab:red"}
LS = {1: "-", 2: "--", 4: ":"}
L, N = 8.0, 256
X = np.arange(-L / 2, L / 2, L / N)


def load(name):
    p = os.path.join(_HERE, name)
    if not os.path.exists(p):
        sys.exit(f"{p} not found -- run the measurement script first.")
    return np.load(p, allow_pickle=False)


def _write(fig, stem):
    png = os.path.join(_HERE, stem + ".png")
    pdf = os.path.join(_HERE, stem + ".pdf")
    fig.savefig(png, dpi=170)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"  wrote {png}\n  wrote {pdf}")
    return png


def _title(ax, s):
    ax.set_title(s, fontsize=10, loc="left")


# ============================================================ fig_operator

def fig_operator():
    d = load("operator_audit.npz")
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.93, bottom=0.075,
                        wspace=0.27, hspace=0.36)

    # (a) spectrum of the symmetric part: the energy form's sign
    ax = axs[0, 0]
    for s in SCHEMES:
        ev = np.sort(d[f"{s}_eig_sym"])
        nneg = int(d[f"{s}_sym_n_negative"])
        ax.plot(np.arange(N), ev, ".", ms=3, color=COL[s],
                label=f"{s}: {nneg} negative, min {ev.min():.3g}")
    ax.axhline(0, color="0.4", lw=0.7)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlabel("eigenvalue index (sorted)")
    ax.set_ylabel(r"eigenvalue of $\frac{1}{2}(D+D^{T})$  [1/cm]")
    ax.legend(fontsize=8, loc="upper left")
    _title(ax, "(a)  the energy form is indefinite under nachbin")

    # (b) the bath's frequencies: omega^2 = eig(D K)
    ax = axs[0, 1]
    for s, mk, ms in (("galerkin", "o", 3.5), ("nachbin", "x", 5)):
        w = np.sqrt(d[f"{s}_eig_DK"].astype(complex))
        g = np.abs(w.imag).max()
        lab = (f"{s}: max growth {g:.2f} /s" if g > 1e-2 else
               f"{s}: all real (max |Im| {g:.0e}, round-off\n"
               f"           of the double zero mode)")
        ax.plot(w.real, np.abs(w.imag), mk, ms=ms, mfc="none", color=COL[s],
                label=lab)
    i = np.argmax(np.abs(np.sqrt(d["nachbin_eig_DK"].astype(complex)).imag))
    wn = np.sqrt(d["nachbin_eig_DK"].astype(complex))[i]
    ax.annotate(f"growing mode near x = {float(d['nachbin_bath_nu0_x']):+.2f} cm,\n"
                f"|k| = {float(d['nachbin_bath_nu0_k']):.0f} /cm, f = "
                f"{abs(wn.real)/2/np.pi:.0f} Hz;\nviscosity nu = 0.2 removes it",
                (abs(wn.real), abs(wn.imag)), (3000, 3.2), fontsize=7.5,
                arrowprops=dict(arrowstyle="->", lw=0.7, color="0.3"))
    ax.set_ylim(-0.3, 6.5)
    ax.set_xlabel(r"Re $\omega$  [rad/s]")
    ax.set_ylabel(r"|Im $\omega$| = growth rate  [1/s]")
    ax.legend(fontsize=8, loc="upper left")
    _title(ax, r"(b)  linear bath, $\gamma=\nu=0$:  $\omega^2 = $ eig$(DK)$")

    # (c) the uniform energy-form offset, and the metric that explains it
    ax = axs[0, 2]
    n = d["mode_n"]
    fr = d["form_ratio"].mean(axis=1)
    frm = d["form_ratio_rescaledM"].mean(axis=1)
    off = L / float(d["stored_int_M_dxi"]) - 1
    ax.plot(n, 100 * fr, "-", color=COL["nachbin"], lw=1.4,
            label="nachbin, stored M")
    ax.plot(n, 100 * frm, "-", color="tab:purple", lw=1.4,
            label=r"nachbin, M rescaled to $\int M\,d\xi = L$")
    ax.axhline(100 * off, color="0.3", ls="--", lw=0.9)
    ax.text(2, 100 * off - 0.15,
            rf"$L/\int M\,d\xi - 1 = {100*off:.2f}\%$",
            fontsize=8, ha="left", va="top", color="0.3")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xlabel("box mode n  (cos and sin averaged)")
    ax.set_ylabel(r"$\langle\phi,D_N\phi\rangle/\langle\phi,D_G\phi\rangle - 1$  [%]")
    ax.set_ylim(-1, 4)
    ax.legend(fontsize=8, loc="center right")
    _title(ax, "(c)  the 2.5% offset is the stored metric")

    # (d) accuracy on flat skylines
    ax = axs[1, 0]
    for h, ls in zip(d["flat_depths"], ("-", "--")):
        for s in SCHEMES:
            t = f"flat{h:g}_{s}"
            err = np.abs(d[f"{t}_rq"] / d[f"{t}_rq_exact"] - 1).mean(axis=1)
            nn = np.arange(1, err.size + 1)
            ax.semilogy(nn, np.maximum(err, 1e-12), ls, color=COL[s], lw=1.1,
                        label=f"{s}, h = {h:g}")
    kF_n = 9.183 * L / (2 * np.pi)
    ax.axvline(kF_n, color="0.5", lw=0.8, ls=":")
    ax.text(kF_n + 1.5, 2e-9, r"$k_F$", fontsize=8, color="0.4")
    ax.set_xlabel("box mode n")
    ax.set_ylabel(r"|$\langle\phi,D\phi\rangle$ / exact $- 1$|")
    ax.set_ylim(1e-9, 3)
    ax.legend(fontsize=7.5, loc="lower right", ncol=2)
    _title(ax, "(d)  flat skyline vs exact |k| tanh(|k|h)")

    # (e) volume: column sums
    ax = axs[1, 1]
    for s in SCHEMES:
        D = d[f"{s}_D"]
        cs = np.abs(D.sum(axis=0)) / np.abs(D).max()
        ax.semilogy(X, np.maximum(cs, 1e-12), "-", color=COL[s], lw=1,
                    label=f"{s}: max {cs.max():.2g}")
    ax.set_xlabel("x  [cm]   (column j of D)")
    ax.set_ylabel(r"$|1^{T}D|_j\,/\,\max|D|$")
    ax.set_ylim(1e-12, 10)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    _title(ax, r"(e)  volume: $\frac{d}{dt}\int\eta = \Delta x\,1^{T}D\phi$")

    # (f) the mirror defect
    ax = axs[1, 2]
    R = np.zeros((N, N))
    R[np.arange(N), (N - np.arange(N)) % N] = 1.0
    for s in SCHEMES:
        D = d[f"{s}_D"]
        md = np.abs(D - R @ D @ R).max(axis=1) / np.abs(D).max()
        ax.semilogy(X, np.maximum(md, 1e-16), "-", color=COL[s], lw=1,
                    label=f"{s}: max {md.max():.2g}")
    ax.set_xlabel("x  [cm]   (row of D)")
    ax.set_ylabel(r"row max $|D - RDR|\,/\,\max|D|$")
    ax.set_ylim(1e-12, 1e-3)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    _title(ax, "(f)  mirror defect: the seed, ~1e-6 (stored digits)")

    fig.suptitle("E0  the two mapped DtoN operators as matrices  "
                 "(N = 256, three-cavity pool)", fontsize=11.5)
    return _write(fig, "fig_operator")


# ============================================================== fig_energy

def fig_energy():
    b, e, m = load("energy_bath.npz"), load("energy_drop.npz"), load("mirror.npz")
    a = load("operator_audit.npz")
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.6))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.075,
                        wspace=0.22, hspace=0.33)

    # (a) E1 energy
    ax = axs[0, 0]
    for s in SCHEMES:
        for dv in (1, 2, 4):
            t, E = b[f"{s}_dt{dv}_t"], b[f"{s}_dt{dv}_E"]
            ax.semilogy(t[1:], np.maximum(np.abs(E[1:] - E[0]) / E[0], 1e-12),
                        LS[dv], color=COL[s], lw=1.0,
                        label=f"{s} dt/{dv}: max {b[f'{s}_dt{dv}_dE']:.2g}")
    gr = float(a["nachbin_growth_rate"])
    tt = np.linspace(0.6, 2.0, 50)
    E_nb = np.abs(b["nachbin_dt1_E"] - b["nachbin_dt1_E"][0]) / b["nachbin_dt1_E"][0]
    anchor = np.interp(2.0, b["nachbin_dt1_t"], E_nb)
    # measured rate: half the log-slope of the energy excess over t > 1.2 s
    msk = b["nachbin_dt1_t"] > 1.2
    meas = 0.5 * np.polyfit(b["nachbin_dt1_t"][msk], np.log(E_nb[msk]), 1)[0]
    print(f"  E1 nachbin: measured energy growth sigma = {meas:.3f}/s "
          f"(fit t > 1.2 s, dt/1)   predicted by E0: {gr:.3f}/s")
    ax.semilogy(tt, anchor * np.exp(2 * gr * (tt - 2.0)), color="k", lw=0.9,
                ls=(0, (1, 1.5)),
                label=rf"$e^{{2\sigma t}}$, $\sigma$ = {gr:.2f}/s predicted (E0);"
                      f" fit {meas:.2f}/s")
    ax.set_ylim(1e-8, 1e5)
    ax.set_xlabel("t  [s]")
    ax.set_ylabel(r"$|E(t)-E_0|\,/\,E_0$")
    ax.legend(fontsize=7.3, loc="upper left", ncol=1)
    _title(ax, r"(a)  E1  bath only, $\gamma=\nu=0$")

    # (b) E1 volume
    ax = axs[0, 1]
    m0 = float(b["amp"]) * float(b["width"]) * np.sqrt(np.pi)
    for s in SCHEMES:
        for dv in (1, 2, 4):
            t, M = b[f"{s}_dt{dv}_t"], b[f"{s}_dt{dv}_mass"]
            ax.semilogy(t[1:], np.maximum(np.abs(M[1:] - M[0]) / m0, 1e-14),
                        LS[dv], color=COL[s], lw=1.0,
                        label=f"{s} dt/{dv}" if dv == 1 else None)
    ax.set_ylim(1e-12, 1)
    ax.set_xlabel("t  [s]")
    ax.set_ylabel(r"$|\int\eta\,dx - \int\eta_0\,dx|\,/\,\int|\eta_0|\,dx$")
    ax.legend(fontsize=8, loc="center right")
    _title(ax, "(b)  E1  volume (all dt overlap)")

    # (c) E2 energy with one droplet
    ax = axs[1, 0]
    for s in SCHEMES:
        for dv in (1, 2, 4):
            if f"{s}_dt{dv}_t" not in e:
                continue
            t, E = e[f"{s}_dt{dv}_t"], e[f"{s}_dt{dv}_E"]
            ax.semilogy(t[1:], np.maximum(np.abs(E[1:] - E[0]) / float(e["E_release"]),
                                          1e-12),
                        LS[dv], color=COL[s], lw=0.9,
                        label=f"{s} dt/{dv}: max {e[f'{s}_dt{dv}_dE_rel']:.2g}")
    ax.set_ylim(1e-8, 1e6)
    ax.set_xlabel("t  [s]")
    ax.set_ylabel(r"$|E(t)-E_0|\,/\,m g h_0$")
    ax.legend(fontsize=7.5, loc="upper left")
    _title(ax, r"(c)  E2  one droplet, right cavity, $\gamma=\nu=0$, no drag")

    # (d) symmetric-state anomaly
    ax = axs[1, 1]
    sty = {"asis": ("tab:blue", "-", "galerkin as built"),
           "asis_dt2": ("tab:cyan", "--", "galerkin as built, dt/2"),
           "sym_seed1e-6": ("tab:green", "-", r"mirror-symmetrised, $x_0$ = 1e-6"),
           "sym_seed1e-9": ("tab:olive", "-", r"mirror-symmetrised, $x_0$ = 1e-9"),
           "nachbin": ("tab:red", "-", "nachbin as built"),
           "sym_seed1e-6_visc": ("0.45", "-",
                                 r"symmetrised, $x_0$ = 1e-6, $\nu$ = 0.2 + drag")}
    for k, (cl, ls, lab) in sty.items():
        t, x = m[f"{k}_t"], np.abs(m[f"{k}_x"])
        n = min(t.size, x.size)
        r = float(m[f"{k}_rate"])
        ax.semilogy(t[1:n], np.maximum(x[1:n], 1e-13), ls, color=cl, lw=1.1,
                    label=lab + (f"  ({r:+.1f}/s)" if np.isfinite(r) else ""))
    ax.text(0.75, 3e-13, "mirror-symmetrised, $x_0$ = 0:  x = 0 exactly "
            "(not drawable on a log axis)", fontsize=7.5, ha="center",
            color="tab:green")
    ax.set_ylim(1e-13, 10)
    ax.set_xlabel("t  [s]")
    ax.set_ylabel("|x(t)|  [cm]")
    ax.legend(fontsize=7.3, loc="upper left")
    _title(ax, r"(d)  droplet released at the mirror point x = 0, $\gamma$ = 0")

    fig.suptitle("E1, E2  conservation at zero forcing, and the symmetric-state "
                 "anomaly", fontsize=11.5)
    return _write(fig, "fig_energy")


# ============================================================ fig_dynamics

STARTS = ("floor", "offset", "kick")
MK = {"floor": "o", "offset": "s", "kick": "^"}


def _windows(d):
    T = float(d["T"])
    return [(lo, hi) for lo, hi in d["windows"] if hi <= T + 1e-9][1:]


def _ensemble_panel(ax, d, key_fmt, ylab, title, logy=False, scale=1.0):
    """One statistic per time window: every run is a marker, so the spread
    WITHIN a scheme (3 starts x 2 dt) is drawn next to the gap BETWEEN them."""
    wins = _windows(d)
    for wi, (lo, hi) in enumerate(wins):
        w = f"{lo:g}-{hi:g}"
        for si, s in enumerate(SCHEMES):
            for sti, st in enumerate(STARTS):
                for dv in (1, 2):
                    v = scale * float(d[f"{s}_{st}_dt{dv}_stat_{key_fmt.format(w=w)}"])
                    xo = wi + (si - 0.5) * 0.36 + (sti - 1) * 0.07 + (dv - 1.5) * 0.03
                    ax.plot(xo, v, MK[st], ms=4.5, color=COL[s],
                            mfc=COL[s] if dv == 1 else "none", mew=0.9)
    ax.set_xticks(range(len(wins)))
    ax.set_xticklabels([f"{lo:g}-{hi:g} s" for lo, hi in wins])
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel(ylab)
    _title(ax, title)


def gap_spread_census(d):
    """Re-derive dynamics.py's gap/spread table from the npz and count how
    often the inter-scheme gap exceeds the larger intra-scheme dt spread."""
    T = float(d["T"])
    wins = [f"{lo:g}-{hi:g}" for lo, hi in d["windows"] if hi <= T + 1e-9][1:]
    keys = ["net_drift", "rms_vx", "frac_outside", "contact_frac", "ratio_all"]
    for w in wins:
        keys += [f"apex_median_{w}", f"apex_max_{w}", f"imp_per_period_{w}",
                 f"eta_max_{w}", f"rms_vx_{w}"]
    vals = []
    for st in STARTS:
        for k in keys:
            g1, g2, n1, n2 = (float(d[f"{s}_{st}_dt{dv}_stat_{k}"])
                              for s in SCHEMES for dv in (1, 2))
            sp = max(abs(g1 - g2), abs(n1 - n2))
            vals.append((abs(0.5 * (g1 + g2) - 0.5 * (n1 + n2)) / sp, st, k))
    r = np.array([v[0] for v in vals])
    big = sorted([v for v in vals if v[0] > 1], reverse=True)
    print(f"  E4 gap/spread: {int((r > 1).sum())} of {r.size} entries > 1, "
          f"{int((r > 3).sum())} > 3, median {np.median(r):.2f}, max {r.max():.2f}")
    for v in big:
        print(f"    {v[0]:5.2f}  start={v[1]:<7} {v[2]}")
    for k in ("eta_max", "apex_median", "imp_per_period"):
        for w in wins:
            g = d[f"pooled_galerkin_{k}_{w}"]
            n = d[f"pooled_nachbin_{k}_{w}"]
            p = np.mean([(a > b) + 0.5 * (a == b) for a in g for b in n])
            print(f"    pooled {k}_{w}: P(galerkin > nachbin) = {p:.2f}   "
                  f"means {g.mean():.4g} / {n.mean():.4g}")


def fig_dynamics():
    d = load("dynamics.npz")
    gap_spread_census(d)
    T = float(d["T"])
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.9, bottom=0.075,
                        wspace=0.27, hspace=0.36)

    # (a) paths decorrelate: why statistics, not trajectories
    ax = axs[0, 0]
    for s in SCHEMES:
        for dv in (1, 2):
            t, x = d[f"{s}_floor_dt{dv}_t"], d[f"{s}_floor_dt{dv}_x"]
            ax.plot(t, x, LS[dv], color=COL[s], lw=0.9, label=f"{s} dt/{dv}")
    ax.axhspan(0.9, 2.1, color="0.92", zorder=0)
    ax.text(0.02, 0.9 + 0.02, "drawn right-cavity walls 0.9 - 2.1", fontsize=7.5,
            color="0.4", transform=ax.get_yaxis_transform(), va="bottom")
    ax.set_xlabel("t  [s]")
    ax.set_ylabel("x  [cm]  (unwrapped)")
    ax.legend(fontsize=7.5, loc="best")
    _title(ax, "(a)  start 'floor': x(t), both schemes, dt and dt/2")

    # (b) every flight apex
    ax = axs[0, 1]
    FLOOR_UM = 10.0
    n_low = n_all = 0
    for s in SCHEMES:
        for st in STARTS:
            for dv in (1, 2):
                ft, ap = d[f"{s}_{st}_dt{dv}_flight_t"], d[f"{s}_{st}_dt{dv}_apex"]
                um = 1e4 * ap
                n_low += int((um < FLOOR_UM).sum())
                n_all += um.size
                ax.plot(ft, np.maximum(um, FLOOR_UM), ".", ms=1.2, color=COL[s],
                        alpha=0.35)
    for s in SCHEMES:
        ax.plot([], [], "o", ms=4, color=COL[s], label=f"{s} (3 starts x 2 dt)")
    ax.set_yscale("log")
    ax.set_ylim(FLOOR_UM * 0.8, 3e4)
    ax.text(0.015, 0.975, f"{n_low} of {n_all} flights peak below\n"
            f"{FLOOR_UM:g} um (some below the undisturbed\nlevel); drawn on the floor",
            transform=ax.transAxes, fontsize=7, color="0.35", va="top")
    ax.set_xlabel("take-off time  [s]")
    ax.set_ylabel("flight apex above undisturbed surface  [um]")
    ax.legend(fontsize=8, loc="upper right", markerscale=1.5)
    _title(ax, "(b)  every flight apex")

    _ensemble_panel(axs[0, 2], d, "apex_median_{w}",
                    "median apex  [mm]", "(c)  median apex per window",
                    scale=10.0)
    _ensemble_panel(axs[1, 0], d, "imp_per_period_{w}",
                    "impacts per drive period", "(d)  impact rate per window")
    _ensemble_panel(axs[1, 1], d, "eta_max_{w}",
                    r"max $|\eta|$  [um]", r"(e)  max $|\eta|$ per window",
                    scale=1e4)
    _ensemble_panel(axs[1, 2], d, "rms_vx_{w}",
                    "rms vx  [cm/s]", "(f)  rms horizontal speed per window",
                    logy=True)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker=MK[st], color="0.3", label=f"start '{st}'")
         for st in STARTS]
    h += [Line2D([], [], ls="", marker="o", color="0.3", label="dt (filled)"),
          Line2D([], [], ls="", marker="o", mfc="none", color="0.3",
                 label="dt/2 (open)")]
    h += [Line2D([], [], ls="", marker="o", color=COL[s], label=s) for s in SCHEMES]
    fig.legend(handles=h, loc="upper center", ncol=7, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.955), frameon=False)
    g = {s: float(d[f"{s}_floor_dt1_stat_gamma"]) for s in SCHEMES}
    fig.suptitle(f"E4  one droplet, right cavity, 0.80 x own gamma_F "
                 f"(galerkin {g['galerkin']:.3f}, nachbin {g['nachbin']:.3f}), "
                 f"nu = 0.2, air drag, T = {T:g} s", fontsize=11.5, y=0.995)
    return _write(fig, "fig_dynamics")


if __name__ == "__main__":
    which = sys.argv[1:] or ["operator", "energy", "dynamics"]
    if "operator" in which:
        fig_operator()
    if "energy" in which:
        fig_energy()
    if "dynamics" in which:
        fig_dynamics()
