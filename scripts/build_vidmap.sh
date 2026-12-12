#!/bin/sh
# Build the native mapper and all bindings against the same Ceres/COLMAP ABI.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
. ./scripts/env_vidmap.sh
native="$HOUSE2MESH_ROOT/.local/vidmap"
deps="$HOUSE2MESH_ROOT/.pixi/envs/default"
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
pybind=$(python -m pybind11 --cmakedir)
export CMAKE_PREFIX_PATH="$native;$deps;$pybind"
configure() {
    if [ "$(uname -s)" = Darwin ]; then
        set -- "$@" -DOpenMP_C_FLAGS='-Xpreprocessor -fopenmp' \
            -DOpenMP_CXX_FLAGS='-Xpreprocessor -fopenmp' \
            -DOpenMP_C_LIB_NAMES=omp -DOpenMP_CXX_LIB_NAMES=omp \
            -DOpenMP_omp_LIBRARY="$deps/lib/libomp.dylib" \
            -DOpenMP_C_INCLUDE_DIR="$deps/include" \
            -DOpenMP_CXX_INCLUDE_DIR="$deps/include"
    fi
    cmake "$@" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DCMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH" \
        -DCMAKE_INSTALL_RPATH="$native/lib;$deps/lib"
}
configure -S vendor/colmap-vidmap -B .work/build-colmap-vidmap \
    -DCMAKE_INSTALL_PREFIX="$native" -DGUI_ENABLED=OFF -DCUDA_ENABLED=OFF \
    -DONNX_ENABLED=OFF -DOPENGL_ENABLED=OFF -DMVS_ENABLED=OFF -DCGAL_ENABLED=OFF \
    -DDOWNLOAD_ENABLED=OFF -DIPO_ENABLED=OFF \
    -DFETCHCONTENT_SOURCE_DIR_POSELIB= \
    -DFETCH_FAISS=OFF
cmake --build .work/build-colmap-vidmap -j 6
cmake --install .work/build-colmap-vidmap
configure -S vendor/colmap-vidmap/python -B .work/build-pycolmap-vidmap \
    -DSKBUILD_PROJECT_NAME=pycolmap -DSKBUILD_PROJECT_VERSION=4.3.0 \
    -DPython_EXECUTABLE="$UV_PROJECT_ENVIRONMENT/bin/python" \
    -DGENERATE_STUBS=OFF -DCMAKE_INSTALL_PREFIX="$site"
cmake --build .work/build-pycolmap-vidmap -j 6
cp -R vendor/colmap-vidmap/python/pycolmap "$site/"
cmake --install .work/build-pycolmap-vidmap
configure -S vendor/pyceres-vidmap -B .work/build-pyceres-vidmap \
    -DSKBUILD_PROJECT_NAME=pyceres -DSKBUILD_PROJECT_VERSION=2.6 \
    -DPython_EXECUTABLE="$UV_PROJECT_ENVIRONMENT/bin/python" \
    -DCMAKE_INSTALL_PREFIX="$site"
cmake --build .work/build-pyceres-vidmap -j 6
cmake --install .work/build-pyceres-vidmap
configure -S vendor/poselib-vidmap -B .work/build-poselib-vidmap \
    -DPYTHON_PACKAGE=ON -DGENERATE_STUBS=OFF \
    -DPython_EXECUTABLE="$UV_PROJECT_ENVIRONMENT/bin/python" \
    -DCMAKE_INSTALL_PREFIX="$site/poselib"
cmake --build .work/build-poselib-vidmap -j 6
cmake --install .work/build-poselib-vidmap
cp vendor/poselib-vidmap/pyposelib/*.py "$site/poselib/"
configure -S vendor/vidmap/extensions/colmap -B .work/build-vidmap \
    -DPython_EXECUTABLE="$UV_PROJECT_ENVIRONMENT/bin/python" \
    -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX="$site"
cmake --build .work/build-vidmap -j 6
cp -R vendor/vidmap/extensions/colmap/python/vidmap_native "$site/"
cmake --install .work/build-vidmap
