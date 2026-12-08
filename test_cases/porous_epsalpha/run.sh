#!/bin/bash
# eps-alpha test (1D): one run in run_<NAME>/, NOUT outputs.
# Environment:
#   MODE        shock (default): compaction shock of colliding slabs against analytic.py, up to the time when the front
#               is 0.25 m from the contact; cycle: compression, unloading and reloading of a sample between two
#               pistons (protocol.py), with the checks of compare.py
#   CASE        shock only: weak (u_p = 50 m/s), mid (300 m/s, default) or strong (1000 m/s, compaction in the
#               power-law branch of alpha_cc, alpha_2 = 1.18); or any number = u_p in m/s
#   VARIANT     new (default): EPSALPHA_ELASTIC_RELOADING 1, compaction history; old: 0, alpha integrated, eps_v
#               sums up the compression only
#   INTEGRATOR  kdk (default) or rk2_adaptive (with -Q ${Q:-1e-4}); the cycle test needs kdk
#   Q           accuracy of rk2_adaptive; if set, the run directory gets the suffix _Q<Q>
#   DX          shock: particle spacing at rest [m] (default 2.5e-4); cycle: N particles in the sample length (default 100)
#   NOUT        number of outputs (default 12 for shock, 100 for cycle)
#   GPU         device number (default 0)
# Then: ./compare.py --plot name.png run_*
set -e
cd "$(dirname "$0")"
MODE=${MODE:-shock}
VARIANT=${VARIANT:-new}
INTEGRATOR=${INTEGRATOR:-kdk}
CASE=${CASE:-mid}
case $MODE in
    shock)
        case $CASE in
            weak) up=50 ;;
            mid) up=300 ;;
            strong) up=1000 ;;
            [0-9]*) up=$CASE ;;
            *) echo "unknown CASE $CASE"; exit 1 ;;
        esac
        exe=./miluphcuda_$VARIANT
        d=run_${CASE}_${VARIANT}_$INTEGRATOR${DX:+_dx$DX}${Q:+_Q$Q}
        ic="--mode shock --up $up --dx ${DX:-2.5e-4}"
        nout=${NOUT:-12} ;;
    cycle)
        [ "$INTEGRATOR" = kdk ] || { echo "the cycle test needs INTEGRATOR=kdk (time of the piston protocol)"; exit 1; }
        exe=./miluphcuda_cycle_$VARIANT
        d=run_cycle_${VARIANT}_$INTEGRATOR${DX:+_n$DX}
        ic="--mode cycle --n ${DX:-100}"
        nout=${NOUT:-100} ;;
    *) echo "unknown MODE $MODE"; exit 1 ;;
esac
[ -x $exe ] || { echo "no $exe, run ./build.sh first"; exit 1; }
case $INTEGRATOR in
    rk2_adaptive) iopt="-I rk2_adaptive -Q ${Q:-1e-4}" ;;
    *) iopt="-I $INTEGRATOR" ;;
esac
rm -rf $d
python3 initial_conditions.py --outdir $d $ic
dt_out=$(awk -v n=$nout '$1 == "t_end" {printf "%.17g", $3 / n}' $d/setup.txt)
echo "running $exe ($MODE, $INTEGRATOR) in $d, $nout outputs every $dt_out s"
t0=$(date +%s)
(cd $d && ../$exe -d "${GPU:-0}" -v -H -A $iopt -f impact.0000 -m material.cfg -n $nout -t $dt_out \
    > output.txt 2> error.txt) || { tail -20 $d/output.txt; tail -20 $d/error.txt; exit 1; }
echo "$(($(date +%s) - t0)) s" > $d/walltime.txt
echo "done in $(cat $d/walltime.txt)"
