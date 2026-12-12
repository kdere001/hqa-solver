"""
Classify a bouncing droplet into Bush's (m, n) modes.

A drop in the (m, n) mode "bounces n times in m forcing periods"
(Bush, Annu. Rev. Fluid Mech. 2015, Fig. 2).  So the whole classification
reduces to measuring the impacts-per-drive-period ratio n/m and confirming the
impact pattern actually repeats with period m/f.

Run this file directly to self-test against synthetic sequences.
"""
import numpy as np

MAX_M = 8


def classify(impact_times, f_drive, discard=0.3, tol=0.12, max_m=MAX_M):
    """
    impact_times : contact-onset times [s], ascending
    f_drive      : drive frequency [Hz]
    discard      : fraction of the record dropped as transient
    tol          : allowed scatter in (t_{i+n} - t_i)*f vs m, in drive periods

    Returns (label, info).  label is "(m,n)", "chaos", or "no bouncing".
    """
    t = np.asarray(impact_times, float)
    if t.size < 6:
        return "no bouncing", dict(reason=f"only {t.size} impacts")
    t = t[int(discard * t.size):]
    if t.size < 5:
        return "no bouncing", dict(reason="too few impacts after transient")

    span = t[-1] - t[0]
    if span <= 0:
        return "no bouncing", dict(reason="zero span")
    ratio = (t.size - 1) / (span * f_drive)        # impacts per drive period

    # Best rational n/m with m <= max_m, preferring the SMALLEST m that fits:
    # (2,2) and (1,1) have the same ratio, so the tie is broken by testing
    # whether the pattern really repeats after 1 period or only after 2.
    best = None
    for m in range(1, max_m + 1):
        n = int(round(ratio * m))
        if n < 1 or n > m:
            continue
        if abs(ratio * m - n) > tol * m:
            continue
        # does the pattern close after m periods? t_{i+n} - t_i should be m/f
        if t.size <= n:
            continue
        gaps = (t[n:] - t[:-n]) * f_drive
        err = np.max(np.abs(gaps - m)) if gaps.size else np.inf
        if err < tol * m:
            best = (m, n, err, ratio)
            break

    if best is None:
        return "chaos", dict(ratio=ratio, n_impacts=t.size)
    m, n, err, ratio = best
    return f"({m},{n})", dict(m=m, n=n, ratio=ratio, closure_err=err,
                              n_impacts=t.size)


def impacts_from_contact(times, contact):
    """Contact-onset times from a boolean contact trace."""
    c = np.asarray(contact, bool)
    t = np.asarray(times, float)
    if c.size < 2:
        return np.array([])
    return t[1:][c[1:] & ~c[:-1]]


# ----------------------------------------------------------------- self-test

def _synth(m, n, f, n_periods=200, jitter=0.0, seed=0):
    """Synthetic impact train for a clean (m,n) mode: n impacts per m periods,
    spread unevenly within the window so (2,2) is distinguishable from (1,1)."""
    rng = np.random.default_rng(seed)
    offsets = np.linspace(0, m, n, endpoint=False) / f
    if n > 1:                       # make the sub-impacts UNEVEN, as (2,2) is
        offsets = offsets + np.linspace(0, 0.25 / f, n)
    out = []
    for p in range(0, n_periods, m):
        out.extend(p / f + offsets)
    t = np.array(sorted(out))
    if jitter:
        t = t + rng.normal(0, jitter / f, t.size)
    return t


if __name__ == "__main__":
    f = 80.0
    print("self-test: synthetic sequences for known modes\n")
    ok = 0, 0
    npass = ntot = 0
    for (m, n) in [(1, 1), (2, 2), (2, 1), (4, 3), (4, 2), (3, 1)]:
        for jit in (0.0, 0.02):
            lab, info = classify(_synth(m, n, f, jitter=jit), f)
            good = lab == f"({m},{n})"
            npass += good; ntot += 1
            print(f"  ({m},{n}) jitter={jit:.2f} -> {lab:>8}  "
                  f"{'ok' if good else 'MISLABELLED'}")
    # chaos must NOT be labelled as a clean mode
    rng = np.random.default_rng(1)
    t = np.cumsum(rng.uniform(0.5, 3.5, 300)) / f
    lab, _ = classify(t, f)
    good = lab == "chaos"
    npass += good; ntot += 1
    print(f"  random intervals     -> {lab:>8}  {'ok' if good else 'FALSE MODE'}")
    # a clean mode with heavy noise should degrade to chaos, not a wrong mode
    lab, _ = classify(_synth(2, 1, f, jitter=0.35, seed=3), f)
    good = lab in ("(2,1)", "chaos")
    npass += good; ntot += 1
    print(f"  (2,1) heavy jitter   -> {lab:>8}  "
          f"{'ok (mode or chaos)' if good else 'WRONG MODE'}")
    print(f"\n{npass}/{ntot} classifier self-tests passed")
