#!/bin/zsh
# Phase 1a: Hopf scan on Nachbin's single cavity (Fig. 1 geometry), N = 256
cd "$(dirname $0)/.."
export OPENBLAS_NUM_THREADS=1
for sch in nachbin galerkin; do for ph in 75 80 85 90 95 100; do for g in 0.78 0.80 0.82 0.84 0.86 0.88 0.90; do
  echo "$sch $ph ${g}F"
done; done; done | xargs -P 6 -L 1 zsh -c 'python nachbin_match.py --run --nd 1 --geom fig1 --N 256 --start paper --T 30 --scheme $0 --phase $1 --gamma $2 > nachbin_match/logs/p1a_$0_ph$1_$2.log 2>&1'
echo PHASE1A DONE
