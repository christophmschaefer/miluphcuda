#!/bin/bash
# Builds the executables of this test (test_cases/porous_shock) from the miluphcuda source tree, 1D, HYDRO, p-alpha:
#   miluphcuda_rm      parameter.h of this directory: PALPHA_ELASTIC_RELOADING 1, PALPHA_RETURN_MAPPING 1
#   miluphcuda_reload  PALPHA_ELASTIC_RELOADING 1, PALPHA_RETURN_MAPPING 0 (alpha integrated, reloading check)
#   miluphcuda_jutzi   PALPHA_ELASTIC_RELOADING 0, PALPHA_RETURN_MAPPING 0 (Jutzi et al. 2008, as the DART runs)
# usage: ./build.sh [source tree, default ../..]
# make variables from the environment, e.g.  CUDA_DIR=/usr/local/cuda-12.8 GPU_ARCH=-arch=sm_80 JOBS=8 ./build.sh
set -e
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "${1:-$here/../..}" && pwd)
for v in rm reload jutzi; do
    b=$here/build_$v
    rm -rf "$b"
    mkdir -p "$b"
    cp -r "$src/src" "$src/include" "$src/Makefile" "$b/"
    cp "$here/parameter.h" "$b/include/parameter.h"
    case $v in
        rm) rl=1; rm=1 ;;
        reload) rl=1; rm=0 ;;
        jutzi) rl=0; rm=0 ;;
    esac
    sed -i -e "s/^#define PALPHA_RETURN_MAPPING [01]/#define PALPHA_RETURN_MAPPING $rm/" \
        -e "s/^#define PALPHA_ELASTIC_RELOADING [01]/#define PALPHA_ELASTIC_RELOADING $rl/" "$b/include/parameter.h"
    [ "$(grep -cE "^#define PALPHA_RETURN_MAPPING $rm|^#define PALPHA_ELASTIC_RELOADING $rl" \
        "$b/include/parameter.h")" = 2 ] || { echo "could not set the p-alpha switches for $v"; exit 1; }
    echo "building in $b"
    make -C "$b" -j "${JOBS:-8}" ${CUDA_DIR:+CUDA_DIR="$CUDA_DIR"} ${GPU_ARCH:+GPU_ARCH="$GPU_ARCH"} \
        > "$b/make.log" 2>&1 || { tail -30 "$b/make.log"; echo "build failed, see $b/make.log"; exit 1; }
    cp "$b/build/miluphcuda" "$here/miluphcuda_$v"
    echo "built $here/miluphcuda_$v"
done
