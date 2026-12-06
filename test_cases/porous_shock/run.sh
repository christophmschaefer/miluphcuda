#!/bin/bash
# Porous shock test (1D): one run in run_<CASE>_<VARIANT>_<INTEGRATOR>[_dx<DX>][_Q<Q>]/, 12 outputs up to 1.2 ms.
# Environment:
#   CASE        partial (default): u_p = 40 m/s, compaction to alpha = 1.238 at 9.75 MPa;
#               full: u_p = 100 m/s, full compaction (alpha = 1) at 40 MPa
#   VARIANT     rm (default): PALPHA_RETURN_MAPPING 1; reload: alpha integrated with PALPHA_ELASTIC_RELOADING 1;
#               jutzi: alpha integrated without the reloading check (Jutzi et al. 2008, as the DART runs)
#   INTEGRATOR  kdk (default) or rk2_adaptive (with -Q ${Q:-1e-4})
#   Q           accuracy of rk2_adaptive; if set, the run directory gets the suffix _Q<Q>
#   DX          particle spacing at rest [m] (default 1e-3); if set, the run directory gets the suffix _dx<DX>
#   GPU         device number (default 0)
# Then: ./compare.py --plot partial.png run_partial_*
set -e
cd "$(dirname "$0")"
CASE=${CASE:-partial}
VARIANT=${VARIANT:-rm}
INTEGRATOR=${INTEGRATOR:-kdk}
case $CASE in
    partial) up=40 ;;
    full) up=100 ;;
    *) echo "unknown CASE $CASE"; exit 1 ;;
esac
exe=./miluphcuda_$VARIANT
[ -x $exe ] || { echo "no $exe, run ./build.sh first"; exit 1; }
case $INTEGRATOR in
    rk2_adaptive) iopt="-I rk2_adaptive -Q ${Q:-1e-4}" ;;
    *) iopt="-I $INTEGRATOR" ;;
esac
d=run_${CASE}_${VARIANT}_$INTEGRATOR${DX:+_dx$DX}${Q:+_Q$Q}
rm -rf $d
python3 initial_conditions.py --outdir $d --up $up --dx "${DX:-1e-3}"
echo "running $exe ($CASE, $INTEGRATOR) in $d"
t0=$(date +%s)
(cd $d && ../$exe -d "${GPU:-0}" -v -H -A $iopt -f impact.0000 -m material.cfg -n 12 -t 1e-4 \
    > output.txt 2> error.txt) || { tail -20 $d/output.txt; tail -20 $d/error.txt; exit 1; }
echo "$(($(date +%s) - t0)) s" > $d/walltime.txt
echo "done in $(cat $d/walltime.txt)"
