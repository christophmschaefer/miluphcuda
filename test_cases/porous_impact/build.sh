#!/bin/bash
# Builds the executables of this test (test_cases/porous_impact) from the miluphcuda source tree:
#   miluphcuda     parameter.h of this directory, the compile-time switches of the DART runs of December 2026
#                  (p-alpha with PALPHA_ELASTIC_RELOADING 0, Collins strength, Grady-Kipp, fast integration scheme,
#                  variable sml, gravitating point masses with REMOVAL_LOG)
#   miluphcuda_rm  the same with PALPHA_RETURN_MAPPING 1 (which needs PALPHA_ELASTIC_RELOADING 1)
# usage: ./build.sh [source tree, default ../..]
# make variables from the environment, e.g.  CUDA_DIR=/usr/local/cuda-12.8 GPU_ARCH=-arch=sm_80 JOBS=8 ./build.sh
set -e
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "${1:-$here/../..}" && pwd)
for v in "" _rm; do
    b=$here/build$v
    rm -rf "$b"
    mkdir -p "$b"
    cp -r "$src/src" "$src/include" "$src/Makefile" "$b/"
    cp "$here/parameter.h" "$b/include/parameter.h"
    if [ -n "$v" ]; then
        sed -i -e 's/^#define PALPHA_RETURN_MAPPING 0/#define PALPHA_RETURN_MAPPING 1/' \
            -e 's/^#define PALPHA_ELASTIC_RELOADING 0/#define PALPHA_ELASTIC_RELOADING 1/' "$b/include/parameter.h"
        [ "$(grep -cE '^#define PALPHA_(RETURN_MAPPING|ELASTIC_RELOADING) 1' "$b/include/parameter.h")" = 2 ] ||
            { echo "could not switch on PALPHA_RETURN_MAPPING"; exit 1; }
    fi
    echo "building in $b"
    make -C "$b" -j "${JOBS:-8}" ${CUDA_DIR:+CUDA_DIR="$CUDA_DIR"} ${GPU_ARCH:+GPU_ARCH="$GPU_ARCH"} \
        > "$b/make.log" 2>&1 || { tail -30 "$b/make.log"; echo "build failed, see $b/make.log"; exit 1; }
    cp "$b/build/miluphcuda" "$here/miluphcuda$v"
    echo "built $here/miluphcuda$v"
done
