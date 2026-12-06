#!/bin/bash
# Porous impact test: one run in run_<VARIANT>_<INTEGRATOR>[_Q<Q>]/, NOUT outputs every ms (default 20 ms).
# Environment:
#   INTEGRATOR  kdk (default) or rk2_adaptive (with -Q ${Q:-1e-4}, as in the DART runs)
#   Q           accuracy of rk2_adaptive; if set, the run directory gets the suffix _Q<Q>
#   NOUT        number of outputs (default 20)
#   VARIANT     prod (default): the switches of the DART runs, no switch of the fast integration scheme;
#               fast: the same with the switch to the reduced bulk modulus (3.59e8 Pa) at t = 10 ms;
#               rm: PALPHA_RETURN_MAPPING 1 (./miluphcuda_rm)
#   GPU         device number (default 0)
# Further options of initial_conditions.py can be given as arguments. Then compare runs with
#   ./compare.py run_prod_rk2_adaptive run_prod_kdk
set -e
cd "$(dirname "$0")"
INTEGRATOR=${INTEGRATOR:-kdk}
VARIANT=${VARIANT:-prod}
exe=./miluphcuda
icopt=
case $VARIANT in
    prod) ;;
    fast) icopt="--transition-time 0.01" ;;
    rm) exe=./miluphcuda_rm ;;
    *) echo "unknown VARIANT $VARIANT"; exit 1 ;;
esac
[ -x $exe ] || { echo "no $exe, run ./build.sh first"; exit 1; }
case $INTEGRATOR in
    rk2_adaptive) iopt="-I rk2_adaptive -Q ${Q:-1e-4}" ;;
    *) iopt="-I $INTEGRATOR" ;;
esac
d=run_${VARIANT}_$INTEGRATOR${Q:+_Q$Q}
rm -rf $d
python3 initial_conditions.py --outdir $d $icopt "$@"
echo "running $exe ($INTEGRATOR, $VARIANT) in $d"
t0=$(date +%s)
(cd $d && ../$exe -d "${GPU:-0}" -v -H -A -s -g $iopt -f impact.0000 -m material.cfg -n "${NOUT:-20}" -t 1e-3 \
    > output.txt 2> error.txt) || { tail -20 $d/output.txt; tail -20 $d/error.txt; exit 1; }
echo "$(($(date +%s) - t0)) s" > $d/walltime.txt
echo "done in $(cat $d/walltime.txt)"
