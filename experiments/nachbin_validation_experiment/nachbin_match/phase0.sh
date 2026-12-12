#!/bin/zsh
# Phase 0 of PLAN_nachbin_match.md: edges/sponge, resolution, thresholds
cd "$(dirname $0)/.."
export OPENBLAS_NUM_THREADS=1
P=nachbin_match.py
L=nachbin_match/logs
python $P --run --nd 2 --gamma 0.87F --scheme nachbin  --phase 85 --T 30          > $L/ref_n.log 2>&1 &
python $P --run --nd 2 --gamma 0.87F --scheme nachbin  --phase 85 --T 30 --sponge > $L/ref_n_sp.log 2>&1 &
python $P --run --nd 2 --gamma 0.87F --scheme galerkin --phase 85 --T 30          > $L/ref_g.log 2>&1 &
python $P --run --nd 2 --gamma 0.87F --scheme galerkin --phase 85 --T 30 --sponge > $L/ref_g_sp.log 2>&1 &
python $P --run --nd 1 --gamma 5.3 --geom fig1 --scheme nachbin --phase 85 --start paper --N 128 --T 30 > $L/f1_N128.log 2>&1 &
python $P --run --nd 1 --gamma 5.3 --geom fig1 --scheme nachbin --phase 85 --start paper --N 256 --T 30 > $L/f1_N256.log 2>&1 &
wait
python $P --threshold --geom three --scheme galerkin --sponge > $L/th_three_g_sp.log 2>&1 &
python $P --threshold --geom three --scheme nachbin  --sponge > $L/th_three_n_sp.log 2>&1 &
python $P --threshold --geom fig1 --scheme nachbin  --N 256  > $L/th_f1_n_N256.log 2>&1 &
python $P --threshold --geom fig1 --scheme galerkin --N 256  > $L/th_f1_g_N256.log 2>&1 &
wait
echo PHASE0 DONE
