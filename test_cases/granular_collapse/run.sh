#!/bin/bash
# Collapse of the aluminium-bar column of Bui et al. (2008) with ./miluphcuda (INVISCID_SPH 1) and, if present,
# ./miluphcuda_standard (INVISCID_SPH 0), then the checks (check.py, writes granular_collapse.png).
# Environment: RES (particles per column height, default 100), INTEGRATOR (default rk2_adaptive; e.g. kdk),
# GPU (device number, default 0).
set -e
cd "$(dirname "$0")"
[ -x ./miluphcuda ] || { echo "no ./miluphcuda, run ./build.sh first"; exit 1; }
RES=${RES:-100}
INTEGRATOR=${INTEGRATOR:-rk2_adaptive}
case $INTEGRATOR in
    rk2_adaptive) iopt="-I rk2_adaptive -Q 1e-4" ;;
    *) iopt="-I $INTEGRATOR" ;;
esac
for v in inviscid standard; do
    exe=./miluphcuda
    [ $v = standard ] && exe=./miluphcuda_standard
    [ -x $exe ] || continue
    d=run_$v
    rm -rf $d
    python3 initial_conditions.py --res "$RES" --outdir $d
    tout=$(awk -F' = ' '$1 == "dt_out" {print $2}' $d/setup.txt)
    nout=$(awk -F' = ' '$1 == "nout" {print $2}' $d/setup.txt)
    echo "running $exe ($INTEGRATOR, res $RES) in $d"
    (cd $d && ../$exe -d "${GPU:-0}" -v -H -A $iopt -k wendlandc2 -t "$tout" -n "$nout" -f column.0000 \
        -m material.cfg > output.txt 2> error.txt) || { tail -20 $d/output.txt; exit 1; }
done
python3 check.py
