# Phase 1a: Hopf scan, Nachbin single cavity (Fig. 1 geometry), N = 256

Prescribed bounce, 2017 force amplitude, start x = 0.45, 30 s. Gamma is a fraction of each operator's own Gamma_F (nachbin 6.034, galerkin 6.181).
Target (Nachbin 2017): static at 0.811 Gamma_F, limit cycle at 0.820.
Classes (p1a_table.py): static (ptp 25-30 s < 0.005 cm); cycNN/PP = sustained limit cycle, ptp cm / period T_F; EXIT = crossed |x| = 0.5 (both EXIT cases are wide cycles ending inside).

```

nachbin  (cycNN/PP = ptp cm / period T_F)
 phase          0.78          0.80          0.82          0.84          0.86          0.88          0.90
    75    cyc0.48/38    cyc0.54/38    cyc0.60/38    cyc0.65/38    cyc0.76/42    cyc0.97/51     EXIT-0.07
    80    cyc0.15/24    cyc0.32/28    cyc0.37/32    cyc0.44/34    cyc0.51/34    cyc0.56/34    cyc0.61/33
    85        static        static    cyc0.03/26    cyc0.03/20    cyc0.27/22    cyc0.37/29    cyc0.50/30
    90        static        static        static        static        static    cyc0.01/36    cyc0.01/26
    95        static        static        static        static        static        static        static
   100        static        static        static        static        static        static        static

galerkin  (cycNN/PP = ptp cm / period T_F)
 phase          0.78          0.80          0.82          0.84          0.86          0.88          0.90
    75    cyc0.61/44    cyc0.69/44    cyc0.70/44    cyc0.73/48    cyc0.89/46    cyc0.95/49     EXIT+0.19
    80        static    cyc0.56/41    cyc0.58/42    cyc0.60/42    cyc0.63/41    cyc0.69/39    cyc0.84/40
    85        static        static    cyc0.43/35    cyc0.35/31    cyc0.50/33    cyc0.61/35    cyc0.71/36
    90        static        static        static        static        static    cyc0.28/24    cyc0.22/22
    95        static        static        static        static        static        static        static
   100        static        static        static        static        static        static        static
```

**Result.** At contact phase 85 (contact centred at 2.91 rad), both operators go from static at 0.80 to a limit cycle at 0.82 Gamma_F: the onset matches Nachbin. Amplitudes differ: nachbin 0.03 cm (period 26 T_F) at 0.82-0.84, jumping to 0.27 at 0.86; galerkin 0.43 cm (35 T_F) right at onset. Phases 75-80 oscillate too early, 90 too late, 95-100 never (static to 0.90).
