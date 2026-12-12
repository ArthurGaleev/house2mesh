#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
. ./scripts/env_gluemap.sh
python scripts/link_gluemap_colmap.py
python scripts/link_gluemap_openmp.py
deps="$HOUSE2MESH_ROOT/.pixi/envs/default"
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
pybind=$(python -m pybind11 --cmakedir)
configure() {
    if [ "$(uname -s)" = Darwin ]; then
        set -- "$@" -DOpenMP_C_FLAGS='-Xpreprocessor -fopenmp' \
            -DOpenMP_CXX_FLAGS='-Xpreprocessor -fopenmp' \
            -DOpenMP_C_LIB_NAMES=omp -DOpenMP_CXX_LIB_NAMES=omp \
            -DOpenMP_omp_LIBRARY="$deps/lib/libomp.dylib" \
            -DOpenMP_C_INCLUDE_DIR="$deps/include" -DOpenMP_CXX_INCLUDE_DIR="$deps/include"
    fi
    cmake "$@" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_STANDARD=17 -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DCMAKE_PREFIX_PATH="$pybind;$deps" -DCMAKE_INSTALL_RPATH="$deps/lib" \
        -DPython_EXECUTABLE="$UV_PROJECT_ENVIRONMENT/bin/python" -DCMAKE_INSTALL_PREFIX="$site"
}
configure -S vendor/pyceres-gluemap -B .work/build-pyceres-gluemap \
    -DSKBUILD_PROJECT_NAME=pyceres -DSKBUILD_PROJECT_VERSION=2.6
cmake --build .work/build-pyceres-gluemap -j 6
cmake --install .work/build-pyceres-gluemap
configure -S vendor/gluemap/gluemap/pybind -B .work/build-gluemap
cmake --build .work/build-gluemap -j 6
cmake --install .work/build-gluemap
python -c 'import torch, pycolmap, pyceres, pygluemap; print("GLUEMAP native bindings ready; Ceres CUDA:", pygluemap.is_cuda_available())'
