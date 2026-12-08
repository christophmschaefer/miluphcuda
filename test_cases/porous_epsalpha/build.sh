#!/bin/bash
# Builds the executables of this test (test_cases/porous_epsalpha) from the miluphcuda source tree, 1D, HYDRO, eps-alpha:
#   miluphcuda_new         parameter.h of this directory: EPSALPHA_ELASTIC_RELOADING 1 (compaction history)
#   miluphcuda_old         EPSALPHA_ELASTIC_RELOADING 0 (alpha integrated, eps_v sums up the compression only)
#   miluphcuda_cycle_new,  the same with a boundary condition in BoundaryConditionsAfterRHS (src/boundary.cu) that moves
#   miluphcuda_cycle_old   the particles of material 1 (pistons) with the velocity protocol of protocol.py
# usage: ./build.sh [source tree, default ../..]
# make variables from the environment, e.g.  CUDA_DIR=/usr/local/cuda-12.8 GPU_ARCH=-arch=sm_80 JOBS=8 ./build.sh
set -e
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "${1:-$here/../..}" && pwd)
for mode in shock cycle; do
    for v in new old; do
        case $v in
            new) rl=1 ;;
            old) rl=0 ;;
        esac
        name=$v
        [ $mode = cycle ] && name=cycle_$v
        b=$here/build_$name
        rm -rf "$b"
        mkdir -p "$b"
        cp -r "$src/src" "$src/include" "$src/Makefile" "$b/"
        cp "$here/parameter.h" "$b/include/parameter.h"
        sed -i -e "s/^#define EPSALPHA_ELASTIC_RELOADING [01]/#define EPSALPHA_ELASTIC_RELOADING $rl/" \
            "$b/include/parameter.h"
        grep -q "^#define EPSALPHA_ELASTIC_RELOADING $rl" "$b/include/parameter.h" \
            || { echo "could not set EPSALPHA_ELASTIC_RELOADING for $name"; exit 1; }
        if [ $mode = cycle ]; then
            python3 - "$b/src/boundary.cu" "$("$here/protocol.py" --c)" <<'PYEOF'
import sys
f, protocol = sys.argv[1], sys.argv[2]
s = open(f).read()
k = s.index("__global__ void BoundaryConditionsAfterRHS(")
func = """/* porous_epsalpha cycle test: piston protocol of protocol.py, the piston moves towards the sample (sign +1) or away */
%s

__device__ static double piston_velocity(double t)
{
    int k;

    for (k = 0; k < PISTON_NSEG; k++) {
        if (t < piston_tend[k])
            return PISTON_V * piston_sign[k];
    }
    return 0.0;
}

""" % protocol
s = s[:k] + func + s[k:]
k = s.index("__global__ void BoundaryConditionsAfterRHS(")
mark = "matId = p_rhs.materialId[i];\n"
j = s.index(mark, k) + len(mark)
piston = """
        /* porous_epsalpha cycle test: the particles of material 1 (pistons) move with the piston protocol */
        if (matId == 1) {
            p.ax[i] = 0.0;
            p.vx[i] = (p.x[i] < 0.0 ? 1.0 : -1.0) * piston_velocity(currentTimeD);
            p.dxdt[i] = p.vx[i];
        }
"""
open(f, "w").write(s[:j] + piston + s[j:])
PYEOF
            grep -q "porous_epsalpha cycle test" "$b/src/boundary.cu" || { echo "could not patch boundary.cu for $name"; exit 1; }
        fi
        echo "building in $b"
        make -C "$b" -j "${JOBS:-8}" ${CUDA_DIR:+CUDA_DIR="$CUDA_DIR"} ${GPU_ARCH:+GPU_ARCH="$GPU_ARCH"} \
            > "$b/make.log" 2>&1 || { tail -30 "$b/make.log"; echo "build failed, see $b/make.log"; exit 1; }
        cp "$b/build/miluphcuda" "$here/miluphcuda_$name"
        echo "built $here/miluphcuda_$name"
    done
done
