#!/bin/zsh
# G3b: robustness of the free trapped walkers, 100 s, starts x0 (from cavity centre) x h0
cd "$(dirname $0)"; mkdir -p logs
export OPENBLAS_NUM_THREADS=1
for p in "0.94 0.15 0.10" "0.94 0.20 0.10" "0.94 0.20 0.17"; do for x0 in -0.15 0.05 0.15; do for h0 in 0.03 0.05 0.08; do
  echo "$p $x0 $h0"; done; done; done | xargs -P 6 -L 1 zsh -c 'python g3.py --run $0 $1 $2 --T 100 --x0 $3 --h0 $4 > logs/g3b_g$0_z$1_C$2_x$3_h$4.log 2>&1'
echo G3B DONE
