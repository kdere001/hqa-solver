#!/bin/zsh
# G1: Galerkin, three cavities, prescribed bounce: where is a trapped oscillating pair?
# pairs: phase {70..90} x Gamma/Gamma_F {0.85..0.97} x force {2pi2, 2pi};  solitary: 2pi2 only
cd "$(dirname $0)/.."
export OPENBLAS_NUM_THREADS=1
{ for ff in 2pi2 2pi; do for ph in 70 75 80 85 90; do for g in 0.85 0.88 0.91 0.94 0.97; do echo "2 $ff $ph ${g}F"; done; done; done
  for ph in 70 75 80 85 90; do for g in 0.85 0.88 0.91 0.94 0.97; do echo "1 2pi2 $ph ${g}F"; done; done
} | xargs -P 6 -L 1 zsh -c 'python nachbin_match.py --run --geom three --scheme galerkin --N 256 --start paper --T 30 --nd $0 --fform $1 --phase $2 --gamma $3 > nachbin_match/logs/g1_nd$0_$1_ph$2_$3.log 2>&1'
echo G1 DONE
