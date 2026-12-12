# G2: initial phase differences, Galerkin, three cavities, prescribed bounce

2026 force, contact phase 80, 0.91 Gamma_F, 100 s. Left drop starts at -1.1; "start" = right drop x0 (paper = +1.12). dp = extra contact delay of the right drop in steps (400 per drive period; 400 = alternate drive cycles). Late window t >= 50 s.

```
  dp  start   amp L  amp R  per L  per R    dphi  lock  t_lock
   0    1.0   0.270  0.289   85.6   85.6    -114  1.00    17.2
   0   1.15   0.270  0.289   85.6   85.6    -113  1.00    22.0
   0    1.3   0.309  0.273   88.4   88.4     -17  0.99     4.4
   0   1.45   0.274  0.313   88.4   88.5     +17  0.99     0.0
   0    1.6   0.313  0.274   88.5   88.5     -17  0.99     0.0
   0   1.75   0.273  0.310   88.4   88.4     +17  0.99     0.0
   0    1.9   0.273  0.310   88.4   88.4     +17  0.99     0.0
   2  paper   0.319  0.304   88.9   88.5     -11  0.98    53.1
   5  paper   0.299  0.187   85.6   85.6    +136  1.00     4.8
  10  paper   0.318  0.022   92.8   30.9    +146  0.08   100.0
  15  paper   0.314  0.016   93.0   46.3    +129  0.28   100.0
 400    1.0   0.294  0.294   89.4   89.4    +180  1.00     0.0
 400   1.15   0.294  0.294   89.4   89.4    -180  1.00     0.0
 400    1.3   0.258  0.280   89.0   89.0     -12  1.00     5.0
 400   1.45   0.294  0.294   89.4   89.4    -180  1.00     0.0
 400    1.6   0.258  0.280   89.0   89.0     -12  1.00     0.0
 400   1.75   0.280  0.258   89.0   89.0     +12  1.00     0.0
 400    1.9   0.336  0.314   93.2   93.2     +52  1.00     0.0
 402  paper   0.285  0.272   89.0   89.0    +139  1.00     7.2
 405  paper   0.295  0.183   87.2   87.2     +88  1.00     8.9
 410  paper   0.277  0.013   84.3   31.3    -115  0.23    97.6
 415  paper   0.277  0.012   84.1   42.2    -126  0.22   100.0

```

dp 0, paper start (G1 run, 30 s): exact mirror state, dphi = 180, amplitudes 0.294/0.294, stable from 5 to 30 s.

**Findings.**
1. Every pair with both drops oscillating frequency-locks (lock >= 0.98, period 86-93 T_F), usually within 0-25 s.
2. The locked phase is not unique (multistability). Same drive cycle: near in-phase +-17 deg (5/7 starts), -114 deg (2/7), exact mirror only from the near-symmetric paper start. Alternate drive cycles: exact mirror 180 deg (3/7), +-12 deg (3/7), +52 deg (1/7).
3. A sub-period vertical offset of 5 steps (0.16 ms, 2.5% of the contact time) moves the locked phase from about -11 to +136 deg; at 10+ steps the delayed drop reaches the static band (contact phase 90) and stops oscillating (single-drop property, as in G1).

Figure: `g2_dphi.png`.
