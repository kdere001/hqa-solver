#!/bin/zsh
# G2: Galerkin, three cavities, prescribed bounce, 2026 force, phase 80, 0.91 Gamma_F, 100 s.
# (a) horizontal start offset: left at -1.1, right at xR, parity 0 and 400 (alternating drive cycles)
# (b) vertical offset: right drop's contact delayed by dp steps (400/drive period), paper starts
cd "$(dirname $0)/.."
export OPENBLAS_NUM_THREADS=1
C="--run --geom three --scheme galerkin --N 256 --T 100 --nd 2 --fform 2pi --phase 80 --gamma 0.91F"
{ for dp in 0 400; do for xr in 1.0 1.15 1.3 1.45 1.6 1.75 1.9; do echo "$dp $xr"; done; done
  for dp in 2 5 10 15 402 405 410 415; do echo "$dp paper"; done
} | xargs -P 6 -L 1 zsh -c '
if [ "$1" = paper ]; then
  python nachbin_match.py '"$C"' --start paper --dphase $0 > nachbin_match/logs/g2_dp$0_paper.log 2>&1
else
  python nachbin_match.py '"$C"' --start paper --dphase $0 --x0 -1.1 $1 --tag xR${1/./p} > nachbin_match/logs/g2_dp$0_xR$1.log 2>&1
fi'
echo G2 DONE
