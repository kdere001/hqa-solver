"""Summaries: flat free-drop runs (sop_verification/sweep/analyze.analyze) and
pinned modal-bath runs (control/summarize.catr logic).

  python summary.py flat [GLOB]      table of runs/*.npz
  python summary.py pin  [NAMES]     compressed regime sequences of pinned/*.json
"""
import glob
import json
import os
import sys

import numpy as np

import phys                                                            # noqa: F401 (paths)
import analyze as an                                                   # sweep/analyze.py

HERE = phys.HERE


def catr(r):                                   # control/summarize.py, verbatim logic
    lab = r['label']
    if lab.startswith('(') and r.get('d_end', 0) > 1e-3 and r.get('label_twin', lab) != lab:
        return 'irr'
    if lab == '(2,1)' and r.get('tc_contact_tau') == r.get('tc_contact_tau'):
        return '(2,1)' + ('1' if r['tc_contact_tau'] > 5 else '2')
    return lab.replace('chaos', 'ch')


def pin_rows(name):
    return sorted(json.load(open(os.path.join(phys.PINNED, f"{name}.json"))), key=lambda r: r['frac'])


def pin_seq(name):
    out, prev = [], None
    for r in pin_rows(name):
        c = catr(r)
        if c != prev:
            out.append(f"{r['frac']:.2f}:{c}")
            prev = c
    return " ".join(out)


def flat_rows(pattern="*.npz"):
    rows = []
    for p in sorted(glob.glob(os.path.join(phys.RUNS, pattern))):
        r = np.load(p, allow_pickle=True)
        a = an.analyze(r)
        a.update(file=os.path.basename(p), frac=float(r["frac"]), load=str(r["load"]),
                 smode=str(r["smode"]), t_c=float(r["t_c"]), zeta=float(r["zeta"]),
                 L=float(r["L"]), dx=float(r["dx"]), s=float(r["s"]))
        rows.append(a)
    return rows


def flat_table(rows):
    hdr = (f"{'load':>4} {'s':>3} {'tc':>5} {'zeta':>5} {'L':>3} {'G/GF':>5} {'regime':>10} "
           f"{'ipp':>5} {'f2':>4} {'ph':>5} {'phsd':>5} {'per':>3} {'v_net':>7} {'walk':>4}")
    lines = [hdr]
    for a in sorted(rows, key=lambda a: (a['load'], a['smode'], a['t_c'], a['zeta'], a['L'], a['frac'])):
        lines.append(f"{a['load']:>4} {a['smode']:>3} {a['t_c']*1e3:5.2f} {a['zeta']:5.3f} {a['L']:3.0f} "
                     f"{a['frac']:5.3f} {a['regime']:>10} {a['ipp']:5.3f} {a['f2']:4.2f} "
                     f"{a['phase_mean']:5.2f} {a['phase_std']:5.2f} {a['period']:3d} "
                     f"{a['v_net']:+7.3f} {'W' if a['walking'] else '':>4}"
                     + ("  BLEW" if np.isfinite(a['blew_up']) else ""))
    return "\n".join(lines)


if __name__ == "__main__":
    if sys.argv[1] == "flat":
        print(flat_table(flat_rows(sys.argv[2] if len(sys.argv) > 2 else "*.npz")))
    else:
        names = sys.argv[2:] or sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(phys.PINNED, "*.json")))
        for n in names:
            print(f"{n:28s} {pin_seq(n)}")
