#!/bin/bash
# Impact of an aluminium sphere (d = 0.635 cm) into Al 6061-T6 at 7 km/s, Prater (1970), with ./miluphcuda in run/,
# then the checks (check.py, writes prater_impact.png).
# Environment: RES (particles per projectile diameter, default 7), INTEGRATOR (default rk2_adaptive; e.g. kdk),
# GPU (device number, default 0). Further options of initial_conditions.py can be given as arguments, e.g.
#   ./run.sh --yield-stress 100e6 --av-alpha 0.5 --av-beta 0
set -e
cd "$(dirname "$0")"
[ -x ./miluphcuda ] || { echo "no ./miluphcuda, run ./build.sh first"; exit 1; }
RES=${RES:-7}
INTEGRATOR=${INTEGRATOR:-rk2_adaptive}
case $INTEGRATOR in
    rk2_adaptive) iopt="-I rk2_adaptive -Q 1e-5" ;;
    *) iopt="-I $INTEGRATOR" ;;
esac
d=run
rm -rf $d
python3 initial_conditions.py --res "$RES" --outdir $d "$@"
tout=$(awk -F' = ' '$1 == "dt_out" {print $2}' $d/setup.txt)
nout=$(awk -F' = ' '$1 == "nout" {print $2}' $d/setup.txt)
echo "running ./miluphcuda ($INTEGRATOR, res $RES) in $d"
(cd $d && ../miluphcuda -d "${GPU:-0}" -v -H -A $iopt -k cubic_spline -t "$tout" -n "$nout" -f impact.0000 \
    -m material.cfg > output.txt 2> error.txt) || { tail -20 $d/output.txt; exit 1; }
python3 check.py
