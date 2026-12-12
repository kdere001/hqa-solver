#!/bin/zsh
# Phase 1b (T2): three cavities, contact phase 85 (from 1a), 0.87 Gamma_F, 100 s
# both operators x {solitary, pair} x {centre, paper} starts
cd "$(dirname $0)/.."
export OPENBLAS_NUM_THREADS=1
for sch in nachbin galerkin; do for nd in 2 1; do for st in centre paper; do
  echo "$sch $nd $st"
done; done; done | xargs -P 6 -L 1 zsh -c 'python nachbin_match.py --run --geom three --N 256 --phase 85 --gamma 0.87F --T 100 --scheme $0 --nd $1 --start $2 > nachbin_match/logs/p1b_$0_nd$1_$2.log 2>&1'
echo PHASE1B DONE
