"""Two-droplet runs at the reference regime (0.94 Gamma_F, zeta = 0.2, C = 0.10,
t_c = 4.9 ms), through two_drop_animation.record / record_window. Output goes to data/.
  python run_cases.py long  A|B     -> 60 s, surface strobed every T_F
  python run_cases.py window A      -> fine recording of 1 s for the bounce figures"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(HERE))                  # repo root
for _p in (_ROOT,
           os.path.join(_ROOT, "common"),
           os.path.join(_ROOT, "experiments", "trapped_walker_experiment"),
           HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import two_drop_animation as T
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)

FRAC, ZETA, C, TC = 0.94, 0.2, 0.10, 0.0049
STARTS = (T.XC[0] - 0.03, T.XC[1] + 0.05)
HEIGHTS = {"A": (0.05, 0.03), "B": (0.05, 0.09)}   # B: different release height -> other vertical phase

mode, case = sys.argv[1], sys.argv[2]
if mode == "long":
    rec = T.record(FRAC, ZETA, C, 60.0, TC, STARTS, HEIGHTS[case], strobe=1, every=4)
    np.savez_compressed(os.path.join(HERE, "data", f"ref_{case}_T60.npz"), **rec)
else:
    w = T.record_window(FRAC, ZETA, C, TC, STARTS, HEIGHTS[case], 20.0, 21.0)
    np.savez_compressed(os.path.join(HERE, "data", f"ref_{case}_win20-21.npz"), **w)
print("done", mode, case)
