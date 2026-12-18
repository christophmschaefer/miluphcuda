#!/bin/bash
# Shear damage test (3D): one run in run_<CASE>_<INTEGRATOR>[_dx<DX>]/, NOUT outputs up to t_end (setup.txt).
# Environment:
#   CASE        p0.0, p0.6, p1.8 (default), p3.5, p6.0: initial pressure in GPa, see reference.py
#   INTEGRATOR  rk2_adaptive (default, with -Q ${Q:-1e-5}), monaghan_pc or euler_pc
#   DX          particle spacing [m] (default 0.04, 125000 particles); if set, the run directory gets the suffix _dx<DX>
#   NSTEPS      minimum number of time steps up to t_end, via the maximum time step -M (default 4000)
#   NOUT        number of outputs (default 20)
#   GPU         device number (default 0)
# Then: ./compare.py --plot shear_damage.png run_*
set -e
cd "$(dirname "$0")"
CASE=${CASE:-p1.8}
INTEGRATOR=${INTEGRATOR:-rk2_adaptive}
[ -x ./miluphcuda ] || { echo "no ./miluphcuda, run ./build.sh first"; exit 1; }
case $INTEGRATOR in
    rk2_adaptive) iopt="-I rk2_adaptive -Q ${Q:-1e-5}" ;;
    *) iopt="-I $INTEGRATOR" ;;
esac
d=run_${CASE}_$INTEGRATOR${DX:+_dx$DX}
rm -rf $d
python3 initial_conditions.py --outdir $d --case $CASE --dx "${DX:-0.04}"
nout=${NOUT:-20}
dt_out=$(awk -v n=$nout '$1 == "t_end" {printf "%.17g", $3 / n}' $d/setup.txt)
dt_max=$(awk -v n=${NSTEPS:-4000} '$1 == "t_end" {printf "%.17g", $3 / n}' $d/setup.txt)
echo "running ./miluphcuda ($CASE, $INTEGRATOR) in $d, $nout outputs every $dt_out s, max. time step $dt_max s"
t0=$(date +%s)
(cd $d && ../miluphcuda -d "${GPU:-0}" -v -H -A $iopt -M $dt_max -f impact.0000 -m material.cfg -n $nout \
    -t $dt_out > output.txt 2> error.txt) || { tail -20 $d/output.txt; tail -20 $d/error.txt; exit 1; }
echo "$(($(date +%s) - t0)) s" > $d/walltime.txt
echo "done in $(cat $d/walltime.txt)"
