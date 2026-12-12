# Phase 1a (2026 force amplitude, fform 2pi = 2017 / pi)

Same single-cavity Hopf scan as RESULTS_phase1a.md, N = 256, 30 s, start 0.45, both operators.

```
force amplitude: 2pi

nachbin  (cycNN/PP = ptp cm / period T_F)
 phase          0.78          0.80          0.82          0.84          0.86          0.88          0.90          0.92          0.94
    70        static    cyc0.09/64    cyc0.49/84    cyc0.65/83    cyc0.78/84    cyc0.93/88     EXIT-0.54     EXIT-0.88     EXIT-0.91
    75        static        static    spiral0.05    cyc0.40/74    cyc0.59/75    cyc0.70/76    cyc0.81/80     EXIT+0.17     EXIT+0.82
    80        static        static        static    cyc0.03/76    cyc0.22/56    cyc0.48/68    cyc0.60/67    cyc0.68/67    cyc0.75/70
    85        static        static        static        static        static    cyc0.07/42    cyc0.26/52    cyc0.45/61    cyc0.54/58
    90        static        static        static        static        static        static    spiral0.01    cyc0.03/36    cyc0.26/44
    95        static        static        static        static        static        static        static        static        static
   100        static        static        static        static        static        static        static        static        static

galerkin  (cycNN/PP = ptp cm / period T_F)
 phase          0.78          0.80          0.82          0.84          0.86          0.88          0.90          0.92          0.94
    70        static   cyc0.39/118    cyc0.58/96    cyc0.70/90    cyc0.82/89     EXIT-0.13     EXIT+0.53     EXIT+0.27     EXIT+0.90
    75        static        static    cyc0.28/83    cyc0.53/86    cyc0.65/83    cyc0.75/83    cyc0.86/86     EXIT+0.62     EXIT+0.70
    80        static        static        static        static    cyc0.46/83    cyc0.59/75    cyc0.67/74    cyc0.75/76    cyc0.90/87
    85        static        static        static        static        static    cyc0.24/60    cyc0.48/73    cyc0.56/66    cyc0.62/62
    90        static        static        static        static        static        static    spiral0.01    cyc0.23/50    cyc0.41/70
    95        static        static        static        static        static        static        static        static        static
   100        static        static        static        static        static        static        static        static        static

```

**Result.** No phase gives his onset with his cycle. The best onsets near 0.81-0.82 (phase 70-75) have periods 64-118 T_F, against 26-29 in his papers; at phase 85 the onset moves to 0.88. The 2017 amplitude (phase 85: static 0.80, cycle 0.82, 0.03 cm, 26 T_F) matches far better, so 2017 (2pi2) stays the reference amplitude; the factor-4 pair amplitude in Phase 1b is not explained by the force normalisation.
