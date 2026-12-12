# Phase 1b: T2, three cavities, contact phase 85, 0.87 Gamma_F, 100 s, N = 256

Prescribed bounce, 2017 force amplitude (2pi2). Both operators x {solitary, pair} x {centre, paper (+-1.1)} starts. Late window t >= 50 s, x strobed per T_F.

```
late window t >= 50 s; amplitude = ptp/2 (cm); v = max |<v_x>_TF| (cm/s)
run                                    drop inside     mean     amp      v    per
g_nd1_centre_T100                         0   1.00  +1.4650  0.0000  0.000    nan
g_nd1_paper_T100                          0   1.00  +1.3019  0.0000  0.000    nan
g_nd2_centre_T100                         0   1.00  -1.3839  0.0000  0.000    nan
g_nd2_centre_T100                         1   1.00  +1.4637  0.0000  0.000    nan
                                       pair: static (no phase defined)
g_nd2_paper_T100                          0   1.00  -1.3035  0.0000  0.000    nan
g_nd2_paper_T100                          1   1.00  +1.3035  0.0000  0.000    nan
                                       pair: static (no phase defined)
n_nd1_centre_T100                         0   1.00  +1.3223  0.0000  0.000    nan
n_nd1_paper_T100                          0   1.00  +1.3781  0.0000  0.000    nan
n_nd2_centre_T100                         0   1.00  -1.3635  0.1130  0.911   33.1
n_nd2_centre_T100                         1   1.00  +1.3628  0.1168  0.919   33.1
                                       pair: dphi = +3.11 rad (+178 deg), lock = 1.00
n_nd2_paper_T100                          0   1.00  -1.3630  0.1125  0.896   33.1
n_nd2_paper_T100                          1   1.00  +1.3629  0.1127  0.914   33.1
                                       pair: dphi = +3.14 rad (+180 deg), lock = 1.00
```

Traces: `p1b_traces.png`.

| | Nachbin (T2) | ours, nachbin operator | ours, Galerkin |
|---|---|---|---|
| solitary | cycle, +-0.02 cm, 29 T_F | static (both starts) | static (both starts) |
| pair | +-0.03 cm, +-0.4 cm/s, 26 T_F, mirror sync | +-0.11 cm, +-0.9 cm/s, 33 T_F, mirror sync (dphi = 180 deg, lock 1.00), both starts | static (both starts) |

**Verdict.** Nachbin operator: right qualitative state (second drop turns a still drop into a mirror-synchronised oscillator; attractor independent of start), but amplitude ~4x, speed ~2x, period +27%: fails the factor-2 / 20% criteria. Galerkin: no oscillation at all. Untested allowed knob: the 2026 force amplitude (2pi, a factor pi from 2pi2).
