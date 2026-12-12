"""
E0 -- audit the two mapped DtoN operators as matrices, before any dynamics.

WHY THIS FILE EXISTS
--------------------
Every dynamical claim about the two schemes reduces to properties of one
256 x 256 matrix each.  Those properties can be read off directly, and they
make PREDICTIONS the time-stepping runs then have to meet:

  symmetry          <phi, D phi> is the kinetic energy only if D = D^T.  An
                    antisymmetric part is invisible to the energy bookkeeping
                    but fully active in the dynamics.

  positivity        a negative eigenvalue of the symmetric part is a flow of
                    negative kinetic energy.  `variable_bottom.tex` claims 18 of
                    256 for the chain in one table and is silent elsewhere; this
                    settles the count for the operator the solver actually uses.

  1^T D = 0         d/dt int eta dx = dx 1^T D phi, so the COLUMN sums of D
                    decide whether the scheme conserves fluid volume.  The row
                    sums D 1 (constants in the kernel) are a different property
                    and the tex reports only those.

  mirror R D R = D  the geometry is mirror symmetric about x = 0.  A droplet at
                    x = 0 can only drift if something breaks that symmetry.

  growth rates      linearise the bath at gamma = nu = 0:
                        eta_t = D phi,  phi_t = -K eta,  K = g - (sigma/rho) d_xx
                    so eta_tt = -D K eta and every eigenvalue lambda of D K
                    gives a mode exp(+- i sqrt(lambda) t).  If D is symmetric
                    PSD, D K is similar to K^1/2 D K^1/2 and every lambda is
                    real and >= 0: pure oscillation.  Any complex lambda gives
                    a growing mode at rate |Im sqrt(lambda)|.  That rate is a
                    sharp, falsifiable prediction for E1.

  metric            the chain divides by the stored metric M; the Galerkin
                    form never uses M.  Over one canonical period int M dxi
                    must equal the pool length L.  If it does not, the chain
                    carries a UNIFORM scale error that no symmetry test sees.
                    Checked directly, and by re-running the chain with M
                    rescaled to integrate to L (a local copy; HQA untouched).

  accuracy          neither property says the operator is RIGHT.  The supplied
                    matrices encode one geometry only, so accuracy is checked on
                    flat skylines, where the exact operator is |k| tanh(|k| h).
                    Those mapping arrays are generated here by `sc_stripmap`, so
                    they are the same construction (periodic cubic splines,
                    n_fine = 2048) but NOT the supplied files.

Writes `operator_audit.npz`, plots nothing.

Run:  python experiments/dton_scheme_experiment/operator_audit.py
"""
import argparse
import os
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                       # noqa: E402
from numpy.fft import fft, ifft, fftfreq

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as c                                                        # noqa: E402
from HQA import create_flat_pool, attach_mapping_to_pool              # noqa: E402

N, L, DX = c.N, c.L, c.DX
K_PHYS = 2 * np.pi * fftfreq(N, d=DX)
FLAT_DEPTHS = (0.4234, 0.02)        # the side-cavity metric depth, and the shelf
N_MODES = 64                        # low Fourier modes for the energy-form ratio
N_FLAT_MODES = 127                  # every box mode below Nyquist, flat check


# ================================================================== pieces

def spectral_matrix(symbol):
    """Dense real matrix of the Fourier multiplier `symbol(k)` on the grid."""
    eye = np.eye(N)
    return np.real(ifft(symbol[:, None] * fft(eye, axis=0), axis=0))


def bath_stiffness():
    """K = g - (sigma/rho) d_xx, the potential-energy operator of the bath."""
    return spectral_matrix(c.G0 + c.SIGMA * K_PHYS ** 2)


def fourier_modes(n_max):
    """cos and sin box modes, n = 1..n_max, each unit-normalised.  (n, 2, N)"""
    out = np.empty((n_max, 2, N))
    for n in range(1, n_max + 1):
        th = 2 * np.pi * n * (c.X + L / 2) / L
        out[n - 1, 0] = np.cos(th) / np.linalg.norm(np.cos(th))
        out[n - 1, 1] = np.sin(th) / np.linalg.norm(np.sin(th))
    return out


def audit(D, R, K):
    """Every matrix property, as plain floats."""
    scale = np.abs(D).max()
    S = 0.5 * (D + D.T)
    out = {}
    out["fro_asym"] = np.linalg.norm(D - D.T) / np.linalg.norm(D)
    out["max_asym"] = np.abs(D - D.T).max() / scale
    ev = np.linalg.eigvals(D)
    out["eig_D"] = ev
    out["eig_max_imag"] = np.abs(ev.imag).max()
    out["eig_min_real"] = ev.real.min()
    out["eig_max_real"] = ev.real.max()
    out["eig_n_complex"] = int((np.abs(ev.imag) > 1e-9 * scale).sum())
    es = np.linalg.eigvalsh(S)
    out["eig_sym"] = es
    out["sym_min"] = es.min()
    out["sym_max"] = es.max()
    # negative beyond round-off: the tolerance is the galerkin build assert's
    out["sym_n_negative"] = int((es < -1e-10 * scale).sum())
    out["colsum_max"] = np.abs(D.sum(axis=0)).max() / scale      # 1^T D
    out["rowsum_max"] = np.abs(D.sum(axis=1)).max() / scale      # D 1
    out["colsum_l1"] = float(np.abs(D.sum(axis=0)).sum() * c.DX)
    out["mirror_max"] = np.abs(D - R @ D @ R).max() / scale
    out["mirror_fro"] = np.linalg.norm(D - R @ D @ R) / np.linalg.norm(D)
    lam = np.linalg.eigvals(D @ K)
    root = np.sqrt(lam.astype(complex))
    out["eig_DK"] = lam
    out["growth_rate"] = np.abs(root.imag).max()                  # 1/s
    out["omega_max"] = np.abs(root.real).max()                    # rad/s
    out["scale"] = scale
    return out


def time_call(f, reps):
    f()
    t0 = time.perf_counter()
    for _ in range(reps):
        f()
    return (time.perf_counter() - t0) / reps


# ========================================================= flat-skyline check

def flat_skyline(depth, scheme):
    """Dense operator for a FLAT skyline of depth `depth` through `scheme`,
    using mapping arrays generated by sc_stripmap, plus the exact operator."""
    from sc_stripmap import Skyline, StripMap
    smap = StripMap(Skyline(steps=[], h_far=depth)).solve()
    xi, A1, A2, M, _ = smap.build_mapping_arrays(c.X, n_fine=2048)
    pool = create_flat_pool(L, depth)
    attach_mapping_to_pool(pool, M, A1, A2, xi, H_can=1.0, scheme=scheme)
    eye = np.eye(N)
    D = np.column_stack([pool.dton(eye[:, j]) for j in range(N)])
    D_exact = spectral_matrix(np.abs(K_PHYS) * np.tanh(np.abs(K_PHYS) * depth))
    return D, D_exact


def flat_accuracy(D, D_exact, modes):
    """Relative operator error, and per-mode Rayleigh-quotient error."""
    rel = np.linalg.norm(D - D_exact) / np.linalg.norm(D_exact)
    rq = np.empty(modes.shape[:2])
    rq_exact = np.empty(modes.shape[:2])
    for n in range(modes.shape[0]):
        for p in range(2):
            v = modes[n, p]
            rq[n, p] = v @ D @ v
            rq_exact[n, p] = v @ D_exact @ v
    return rel, rq, rq_exact


# ================================================ the stored matrices themselves

def stored_matrix_checks():
    """
    Properties of the supplied A1/A2/M/xi files, independent of any scheme.

      A1 partition of unity   columns of A1 sum to 1 (spline weights).  Any
                              defect is the floor on Galerkin's 1^T D.
      int M dxi vs L          the metric must integrate to the pool length.
      dx/dxi from A1 vs M     the map A1 implies, against the M the chain uses.
      mirror asymmetry        of P = A1^T E, A2 and M under the exact physical
                              and canonical reflections: the seed any
                              symmetric-state drift starts from.
    """
    M, A1, A2, xi = _load()
    nf = len(xi)
    dxi = (xi[-1] - xi[0]) / (nf - 1)
    out = {}
    out["A1_colsum_dev"] = np.abs(A1.sum(axis=0) - 1.0).max()
    out["int_M_dxi"] = dxi * M.sum()
    out["int_M_dxi_meandiff"] = np.diff(xi).mean() * M.sum()
    xn = np.concatenate([c.X, [c.X[0] + L]])
    x_of_xi = (A1 * xn[:, None]).sum(axis=0)
    out["dxdxi_over_M_median"] = np.median(np.gradient(x_of_xi, dxi) / M)
    E = np.zeros((N + 1, N))
    E[np.arange(N), np.arange(N)] = 1.0
    E[N, 0] = 1.0
    P = A1.T @ E
    rc = (nf - np.arange(nf)) % nf                 # xi_j -> -xi_j (xi[1024] = 0)
    rp = c.MIRROR
    out["xi_centre_offset"] = 0.5 * (xi[0] + xi[0] + nf * dxi)
    out["P_mirror"] = np.abs(P - P[rc][:, rp]).max() / np.abs(P).max()
    out["A2_mirror"] = np.abs(A2 - A2[rc][:, rp]).max() / np.abs(A2).max()
    out["M_mirror"] = np.abs(M - M[rc]).max() / M.max()
    return out, (M, A1, A2, xi)


def _load():
    from geometry import load_matrices
    return load_matrices()


def nachbin_rescaled_M(mats):
    """The chain with M rescaled so that int M dxi = L exactly.  Built on a
    LOCAL pool object; the stored files and HQA are not touched."""
    from geometry import POOL_PARAMS, RATIO_EXTRA
    from HQA import create_piecewise_pool
    M, A1, A2, xi = mats
    dxi = (xi[-1] - xi[0]) / (len(xi) - 1)
    Ms = M * L / (dxi * M.sum())
    pool = create_piecewise_pool(POOL_PARAMS, ratio_extra=RATIO_EXTRA)
    attach_mapping_to_pool(pool, Ms, A1, A2, xi, H_can=1.0, scheme="nachbin")
    eye = np.eye(N)
    return np.column_stack([pool.dton(eye[:, j]) for j in range(N)])


def linear_bath(D, nu):
    """
    The full linearised bath at gamma = 0 as a 2N x 2N generator:

        eta_t = D phi + 2 nu d_xx eta,     phi_t = -K eta + 2 nu d_xx phi

    Returns (max Re of its eigenvalues, that mode's |Im| frequency, the
    eta-centroid x of that mode, its dominant |k|).
    """
    K = bath_stiffness()
    Dxx = spectral_matrix(-K_PHYS ** 2)
    A = np.block([[2 * nu * Dxx, D], [-K, 2 * nu * Dxx]])
    ev, V = np.linalg.eig(A)
    i = int(np.argmax(ev.real))
    eta = np.abs(V[:N, i])
    w = eta ** 2 / (eta ** 2).sum()
    kk = np.abs(fft(V[:N, i]))
    return (ev[i].real, abs(ev[i].imag), float((w * c.X).sum()),
            float(np.abs(K_PHYS)[np.argmax(kk)]))


# ===================================================================== main

def main(skip_flat=False):
    R = c.mirror_matrix()
    K = bath_stiffness()
    modes = fourier_modes(N_MODES)
    res = {}
    D = {}
    for s in c.SCHEMES:
        D[s] = c.dense_operator(s)
        a = audit(D[s], R, K)
        res.update({f"{s}_{k}": v for k, v in a.items()})
        res[f"{s}_D"] = D[s]

    # the solver's own dton must be the dense matrix, or nothing below applies
    rng = np.random.default_rng(0)
    for s in c.SCHEMES:
        pool, _ = c.get_pool(s)
        v = rng.standard_normal(N)
        res[f"{s}_dense_vs_solver"] = (np.abs(D[s] @ v - pool.dton(v)).max()
                                       / np.abs(pool.dton(v)).max())

    # energy forms on low modes: <phi, D phi> nachbin / galerkin - 1
    ratio = np.empty((N_MODES, 2))
    for n in range(N_MODES):
        for p in range(2):
            v = modes[n, p]
            ratio[n, p] = (v @ D["nachbin"] @ v) / (v @ D["galerkin"] @ v) - 1.0
    res["form_ratio"] = ratio
    res["mode_n"] = np.arange(1, N_MODES + 1)

    # cost, measured in-process, single call
    w = np.exp(-((c.X - 1.4375) / 0.1) ** 2)
    for s in c.SCHEMES:
        pool, _ = c.get_pool(s)
        res[f"{s}_us_per_dton"] = 1e6 * time_call(lambda: pool.dton(w), 200)
    # the stored files themselves
    chk, mats = stored_matrix_checks()
    res.update({f"stored_{k}": v for k, v in chk.items()})
    Dr = nachbin_rescaled_M(mats)
    ratio_r = np.empty((N_MODES, 2))
    for n in range(N_MODES):
        for p in range(2):
            v = modes[n, p]
            ratio_r[n, p] = (v @ Dr @ v) / (v @ D["galerkin"] @ v) - 1.0
    res["form_ratio_rescaledM"] = ratio_r
    ar = audit(Dr, R, K)
    for k in ("fro_asym", "sym_n_negative", "sym_min", "colsum_max",
              "growth_rate", "eig_max_imag"):
        res[f"nachbinM_{k}"] = ar[k]

    # growth of the linear bath with and without viscosity
    for s in c.SCHEMES:
        for nu in (0.0, c.NU):
            gr, fq, xc, kd = linear_bath(D[s], nu)
            tag = f"{s}_bath_nu{nu:g}"
            res[f"{tag}_rate"], res[f"{tag}_freq"] = gr, fq
            res[f"{tag}_x"], res[f"{tag}_k"] = xc, kd

    res["m_a_galerkin"] = c.added_mass("galerkin")
    res["m_a_nachbin"] = c.added_mass("nachbin")
    res["k_shared"] = c.spring_constant()

    if not skip_flat:
        fmodes = fourier_modes(N_FLAT_MODES)
        for h in FLAT_DEPTHS:
            for s in c.SCHEMES:
                Df, De = flat_skyline(h, s)
                rel, rq, rqe = flat_accuracy(Df, De, fmodes)
                tag = f"flat{h:g}_{s}"
                res[f"{tag}_rel_err"] = rel
                res[f"{tag}_rq"] = rq
                res[f"{tag}_rq_exact"] = rqe
                res[f"{tag}_fro_asym"] = (np.linalg.norm(Df - Df.T)
                                          / np.linalg.norm(Df))
                res[f"{tag}_sym_min"] = np.linalg.eigvalsh(0.5 * (Df + Df.T)).min()
                res[f"{tag}_colsum_max"] = (np.abs(Df.sum(axis=0)).max()
                                            / np.abs(Df).max())
    res["flat_depths"] = np.array(FLAT_DEPTHS)

    report(res, skip_flat)
    path = os.path.join(_HERE, "operator_audit.npz")
    np.savez_compressed(path, **res)
    print(f"\nsaved {path}")


def report(r, skip_flat):
    print("E0  operator audit, N = 256, mapped three-cavity pool\n")
    rows = [
        ("dense matrix == solver dton (rel)", "dense_vs_solver", "{:.1e}"),
        ("asymmetry ||D-D^T||_F/||D||_F", "fro_asym", "{:.3e}"),
        ("asymmetry max|D-D^T|/max|D|", "max_asym", "{:.3e}"),
        ("eig(D): max |Im|", "eig_max_imag", "{:.4f}"),
        ("eig(D): # complex", "eig_n_complex", "{:d}"),
        ("eig(D): min Re", "eig_min_real", "{:.3e}"),
        ("eig(D): max Re", "eig_max_real", "{:.2f}"),
        ("eig(sym part): # negative", "sym_n_negative", "{:d}"),
        ("eig(sym part): min", "sym_min", "{:.3e}"),
        ("eig(sym part): max", "sym_max", "{:.2f}"),
        ("column sums max|1^T D|/max|D|", "colsum_max", "{:.3e}"),
        ("row sums    max|D 1|/max|D|", "rowsum_max", "{:.3e}"),
        ("mirror max|D-RDR|/max|D|", "mirror_max", "{:.3e}"),
        ("mirror ||D-RDR||_F/||D||_F", "mirror_fro", "{:.3e}"),
        ("bath growth rate max|Im sqrt eig(DK)| 1/s", "growth_rate", "{:.4e}"),
        ("bath max frequency rad/s", "omega_max", "{:.1f}"),
        ("cost per dton call (us)", "us_per_dton", "{:.1f}"),
    ]
    print(f"  {'':44} {'galerkin':>12} {'nachbin':>12}")
    for lab, key, fmt in rows:
        g, n = r[f"galerkin_{key}"], r[f"nachbin_{key}"]
        print(f"  {lab:44} {fmt.format(g):>12} {fmt.format(n):>12}")
    print(f"\n  added mass at x=0: galerkin {r['m_a_galerkin']:.5f}  "
          f"nachbin {r['m_a_nachbin']:.5f} g/cm   "
          f"(ratio {r['m_a_nachbin']/r['m_a_galerkin']-1:+.2%})")
    print(f"  shared spring k = {r['k_shared']:.2f} (from galerkin m_a)")
    print("\n  the stored matrices (scheme-independent):")
    print(f"    A1 partition of unity  max|colsum - 1| = {r['stored_A1_colsum_dev']:.2e}")
    print(f"    int M dxi = {r['stored_int_M_dxi']:.6f}  (dxi = span/(n-1));  "
          f"{r['stored_int_M_dxi_meandiff']:.6f}  (dxi = mean diff)   L = {L}")
    print(f"    median (dx/dxi from A1) / M = {r['stored_dxdxi_over_M_median']:.6f}"
          f"   L/int M dxi = {L / r['stored_int_M_dxi']:.6f}")
    print(f"    mirror asymmetry  P {r['stored_P_mirror']:.2e}   A2 "
          f"{r['stored_A2_mirror']:.2e}   M {r['stored_M_mirror']:.2e}"
          f"   (xi grid centre offset {r['stored_xi_centre_offset']:.2e})")
    print("\n  linear bath at gamma=0: max growth rate (1/s), its frequency, "
          "centroid, |k|")
    for s in c.SCHEMES:
        for nu in (0.0, c.NU):
            t = f"{s}_bath_nu{nu:g}"
            print(f"    {s:>9} nu={nu:<4g} rate {r[t+'_rate']:+.4e}   "
                  f"omega {r[t+'_freq']:8.1f} rad/s   x {r[t+'_x']:+.3f}   "
                  f"|k| {r[t+'_k']:.1f} /cm")
    fr = r["form_ratio"]
    print("\n  energy form <phi,D_nachbin phi>/<phi,D_galerkin phi> - 1, box modes:")
    for n in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64):
        print(f"    n={n:3d}  cos {fr[n-1,0]:+.4f}   sin {fr[n-1,1]:+.4f}")
    print(f"    over n=1..12 (up to k_F): mean {fr[:12].mean():+.4f}  "
          f"range [{fr[:12].min():+.4f}, {fr[:12].max():+.4f}]")
    print(f"    over n=1..32: mean {fr[:32].mean():+.5f}  range "
          f"[{fr[:32].min():+.5f}, {fr[:32].max():+.5f}]   "
          f"L/int(M dxi) - 1 = {L / r['stored_int_M_dxi'] - 1:+.5f}")
    fm = r["form_ratio_rescaledM"]
    print(f"    WITH M RESCALED to int M dxi = L: n=1..32 mean {fm[:32].mean():+.5f}"
          f"  range [{fm[:32].min():+.5f}, {fm[:32].max():+.5f}]")
    print(f"      rescaled chain: asym {r['nachbinM_fro_asym']:.3e}  "
          f"# neg sym eig {r['nachbinM_sym_n_negative']}  "
          f"|1^T D| {r['nachbinM_colsum_max']:.3e}  "
          f"bath growth {r['nachbinM_growth_rate']:.3f}/s")
    if skip_flat:
        return
    print("\n  flat skylines (sc_stripmap arrays), exact = |k| tanh(|k| h):")
    for h in r["flat_depths"]:
        for s in c.SCHEMES:
            t = f"flat{h:g}_{s}"
            rq, rqe = r[f"{t}_rq"], r[f"{t}_rq_exact"]
            e12 = np.abs(rq[:12] / rqe[:12] - 1).max()
            e64 = np.abs(rq[:64] / rqe[:64] - 1).max()
            print(f"    h={h:<7g} {s:>9}: ||D-D_ex||/||D_ex|| = "
                  f"{r[t+'_rel_err']:.3e}   max mode err n<=12 {e12:.2e}"
                  f"  n<=64 {e64:.2e}   asym {r[t+'_fro_asym']:.2e}"
                  f"   sym min {r[t+'_sym_min']:+.2e}"
                  f"   |1^T D| {r[t+'_colsum_max']:.1e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-flat", action="store_true",
                    help="skip the sc_stripmap flat-skyline accuracy check")
    a = ap.parse_args()
    main(skip_flat=a.skip_flat)
