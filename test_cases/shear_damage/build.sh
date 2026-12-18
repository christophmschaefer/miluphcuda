#!/bin/bash
# Builds the executable of this test (test_cases/shear_damage) from the miluphcuda source tree: the default
# include/parameter.h with 3D, SOLID, COLLINS_PLASTICITY, FRAGMENTATION, SHEAR_DAMAGE, no porosity, fixed sml,
# no fast integration scheme.
# usage: ./build.sh [source tree, default ../..]
# make variables from the environment (CC, CUDA_DIR, GPU_ARCH), e.g.  CUDA_DIR=/usr/local/cuda-12.8 GPU_ARCH=-arch=sm_61 JOBS=8 ./build.sh
set -e
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "${1:-$here/../..}" && pwd)
b=$here/build
rm -rf "$b"
mkdir -p "$b"
cp -r "$src/src" "$src/include" "$src/Makefile" "$b/"
switches="DIM=3 SOLID=1 HYDRO=0 INTEGRATE_DENSITY=1 INTEGRATE_ENERGY=1 FRAGMENTATION=1 DAMAGE_ACTS_ON_S=0
    VON_MISES_PLASTICITY=0 DRUCKER_PRAGER_PLASTICITY=0 MOHR_COULOMB_PLASTICITY=0 COLLINS_PLASTICITY=1
    COLLINS_PLASTICITY_INCLUDE_MELT_ENERGY=0 COLLINS_PLASTICITY_SIMPLE=0 MURDOCH_ENVELOPE=0 SHEAR_DAMAGE=1
    LOW_DENSITY_WEAKENING=0 JC_PLASTICITY=0 PALPHA_POROSITY=0 STRESS_PALPHA_POROSITY=0 SIRONO_POROSITY=0
    EPSALPHA_POROSITY=0 STRESS_EPSALPHA_POROSITY=0 FAST_INTEGRATION_SCHEME=0 VARIABLE_SML=0 INTEGRATE_SML=0
    READ_INITIAL_SML_FROM_PARTICLE_FILE=0 MAX_NUM_FLAWS=1 HDF5IO=1"
for s in $switches; do
    k=${s%=*}; v=${s#*=}
    sed -i -E "s/^#define $k [0-9]+/#define $k $v/" "$b/include/parameter.h"
    grep -qE "^#define $k $v( |$)" "$b/include/parameter.h" || { echo "could not set $k = $v in parameter.h"; exit 1; }
done
echo "building in $b"
make -C "$b" -j "${JOBS:-8}" ${CC:+CC="$CC"} ${CUDA_DIR:+CUDA_DIR="$CUDA_DIR"} ${GPU_ARCH:+GPU_ARCH="$GPU_ARCH"} \
    > "$b/make.log" 2>&1 || { tail -30 "$b/make.log"; echo "build failed, see $b/make.log"; exit 1; }
cp "$b/build/miluphcuda" "$here/miluphcuda"
echo "built $here/miluphcuda"
