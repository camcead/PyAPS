#!/bin/bash
# PCA versions of a set of FERRE grids: plan, build, verify and join every arm product.
# usage: build_all.sh GRIDDIR OUTDIR PREFIX "GRID IDS" "MODES"      e.g. build_all.sh templates_FR templates_FR_PCA m "1 2 3 4 5" "LIFU MOS"
# Existing results are kept, so an interrupted run can be started again. Needs numpy and scipy.
G=$1; O=$2; P=$3; IDS=$4; MODES=$5; B="$(dirname "$0")/build_pca.py"; mkdir -p "$O"
for i in $IDS; do for M in $MODES; do
  n=${P}_rweave$i-$M
  for arms in "BLUEL11 REDL11" "BLUEH11 GREENH11 REDH11" "BLUEL11_REDL11"; do
    names=""; for a in $arms; do names="$names ${n}_$a"; done
    last=${names##* }; [ -e "$O/$last.json" ] && grep -q verify "$O/$last.json" && continue
    python "$B" plan "$G" "$O" $names && python "$B" build "$G" "$O" $names && python "$B" verify "$G" "$O" $names || echo "FAILED $names"
  done
  for pair in "BLUEL11 REDL11" "BLUEH11 REDH11" "GREENH11 REDH11"; do set -- $pair; python "$B" join "$O" ${n}_$1 ${n}_$2 || echo "FAILED join $n $pair"; done
done; done
echo "ALL DONE $P $IDS"
