#!/bin/bash
# Builds the executable of this test (test_cases/prater_impact) from the miluphcuda source tree with parameter.h of
# this directory (3D, SOLID, Tillotson, VON_MISES_PLASTICITY, no porosity, constant sml).
# usage: ./build.sh [source tree, default ../..]
# make variables from the environment, e.g.  CUDA_DIR=/usr/local/cuda-12.8 GPU_ARCH=-arch=sm_80 JOBS=8 ./build.sh
set -e
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "${1:-$here/../..}" && pwd)
b=$here/build
rm -rf "$b"
mkdir -p "$b"
cp -r "$src/src" "$src/include" "$src/Makefile" "$b/"
cp "$here/parameter.h" "$b/include/parameter.h"
echo "building in $b"
make -C "$b" -j "${JOBS:-8}" ${CUDA_DIR:+CUDA_DIR="$CUDA_DIR"} ${GPU_ARCH:+GPU_ARCH="$GPU_ARCH"} \
    > "$b/make.log" 2>&1 || { tail -30 "$b/make.log"; echo "build failed, see $b/make.log"; exit 1; }
cp "$b/build/miluphcuda" "$here/miluphcuda"
echo "built $here/miluphcuda"
