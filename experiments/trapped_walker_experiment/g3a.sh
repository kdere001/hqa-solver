#!/bin/zsh
# G3a: one free drop in the right cavity, Galerkin pool, 40 s
cd "$(dirname $0)"; mkdir -p logs
export OPENBLAS_NUM_THREADS=1
for C in 0.05 0.10 0.17 0.25; do for z in 0.15 0.20 0.30 0.40; do for g in 0.85 0.88 0.91 0.94 0.97; do
  echo "$g $z $C"; done; done; done | xargs -P 6 -L 1 zsh -c 'python g3.py --run $0 $1 $2 --T 40 > logs/g3a_g$0_z$1_C$2.log 2>&1'
echo G3A DONE
