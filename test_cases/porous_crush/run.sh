#!/bin/bash
# Crush-curve test (1D): one run in run_<MATERIAL>_v<V>_<VARIANT>_<INTEGRATOR>[_n<N>][_Q<Q>][_nout<NOUT>]/, NOUT
# outputs up to alpha_m = 1.2.
# Environment:
#   MATERIAL    pumice (default, Jutzi et al. 2009) or dart (matrix of the DART runs)
#   V           piston velocity [m/s] (default 1)
#   VARIANT     rm (default): PALPHA_RETURN_MAPPING 1; reload: alpha integrated with PALPHA_ELASTIC_RELOADING 1;
#               jutzi: alpha integrated without the reloading check (Jutzi et al. 2008, as the DART runs)
#   INTEGRATOR  kdk (default) or rk2_adaptive (with -Q ${Q:-1e-4})
#   Q           accuracy of rk2_adaptive; if set, the run directory gets the suffix _Q<Q>
#   N           particles in the sample length l_0 = 5 mm (default 100); if set, suffix _n<N>
#   NOUT        number of outputs (default 50); if set, suffix _nout<NOUT>
#   GPU         device number (default 0)
# Then: ./compare.py --plot crush.png run_*
set -e
cd "$(dirname "$0")"
MATERIAL=${MATERIAL:-pumice}
V=${V:-1}
VARIANT=${VARIANT:-rm}
INTEGRATOR=${INTEGRATOR:-kdk}
exe=./miluphcuda_$VARIANT
[ -x $exe ] || { echo "no $exe, run ./build.sh first"; exit 1; }
case $INTEGRATOR in
    rk2_adaptive) iopt="-I rk2_adaptive -Q ${Q:-1e-4}" ;;
    *) iopt="-I $INTEGRATOR" ;;
esac
d=run_${MATERIAL}_v${V}_${VARIANT}_$INTEGRATOR${N:+_n$N}${Q:+_Q$Q}${NOUT:+_nout$NOUT}
rm -rf $d
python3 initial_conditions.py --outdir $d --material $MATERIAL --v $V --n "${N:-100}"
nout=${NOUT:-50}
dt_out=$(awk -v n=$nout '$1 == "t_end" {printf "%.17g", $3 / n}' $d/setup.txt)
echo "running $exe ($MATERIAL, v = $V m/s, $INTEGRATOR) in $d, $nout outputs every $dt_out s"
t0=$(date +%s)
(cd $d && ../$exe -d "${GPU:-0}" -v -H -A $iopt -f impact.0000 -m material.cfg -n $nout -t $dt_out \
    > output.txt 2> error.txt) || { tail -20 $d/output.txt; tail -20 $d/error.txt; exit 1; }
echo "$(($(date +%s) - t0)) s" > $d/walltime.txt
echo "done in $(cat $d/walltime.txt)"
