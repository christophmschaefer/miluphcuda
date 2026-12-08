#!/bin/bash
# Porous shock test (1D): one run in run_<CASE>_<VARIANT>_<INTEGRATOR>[_dx<DX>][_Q<Q>][_av<alpha>]/, NOUT outputs
# up to the time when the compaction front is 0.25 m from the contact.
# Environment:
#   CASE        partial (default): DART matrix, u_p = 40 m/s, compaction to alpha = 1.238 at 9.75 MPa;
#               full: DART matrix, u_p = 100 m/s, full compaction (alpha = 1) at 40 MPa;
#               pumice<u_p>, e.g. pumice200: pumice of Jutzi et al. (2009) with u_p = 200 m/s
#   VARIANT     rm (default): PALPHA_RETURN_MAPPING 1; reload: alpha integrated with PALPHA_ELASTIC_RELOADING 1;
#               jutzi: alpha integrated without the reloading check (Jutzi et al. 2008, as the DART runs)
#   INTEGRATOR  kdk (default) or rk2_adaptive (with -Q ${Q:-1e-4})
#   Q           accuracy of rk2_adaptive; if set, the run directory gets the suffix _Q<Q>
#   DX          particle spacing at rest [m] (default 2.5e-4); if set, the run directory gets the suffix _dx<DX>
#   AV          "alpha beta" of the artificial viscosity (default "1 2"); if set, suffix _av<alpha>
#   NOUT        number of outputs (default 12)
#   GPU         device number (default 0)
# Then: ./compare.py --plot partial.png run_partial_*
set -e
cd "$(dirname "$0")"
CASE=${CASE:-partial}
VARIANT=${VARIANT:-rm}
INTEGRATOR=${INTEGRATOR:-kdk}
case $CASE in
    partial) material=dart; up=40 ;;
    full) material=dart; up=100 ;;
    pumice[0-9]*) material=pumice; up=${CASE#pumice} ;;
    *) echo "unknown CASE $CASE"; exit 1 ;;
esac
exe=./miluphcuda_$VARIANT
[ -x $exe ] || { echo "no $exe, run ./build.sh first"; exit 1; }
case $INTEGRATOR in
    rk2_adaptive) iopt="-I rk2_adaptive -Q ${Q:-1e-4}" ;;
    *) iopt="-I $INTEGRATOR" ;;
esac
read -r -a av <<< "${AV:-1 2}"
d=run_${CASE}_${VARIANT}_$INTEGRATOR${DX:+_dx$DX}${Q:+_Q$Q}${AV:+_av${av[0]}}
rm -rf $d
python3 initial_conditions.py --outdir $d --material $material --up $up --dx "${DX:-2.5e-4}" --av "${av[0]}" "${av[1]}"
nout=${NOUT:-12}
dt_out=$(awk -v n=$nout '$1 == "t_end" {printf "%.17g", $3 / n}' $d/setup.txt)
echo "running $exe ($CASE, $INTEGRATOR) in $d, $nout outputs every $dt_out s"
t0=$(date +%s)
(cd $d && ../$exe -d "${GPU:-0}" -v -H -A $iopt -f impact.0000 -m material.cfg -n $nout -t $dt_out \
    > output.txt 2> error.txt) || { tail -20 $d/output.txt; tail -20 $d/error.txt; exit 1; }
echo "$(($(date +%s) - t0)) s" > $d/walltime.txt
echo "done in $(cat $d/walltime.txt)"
