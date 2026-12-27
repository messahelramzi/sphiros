#!/usr/bin/env bash
# Builds the pinned source dependencies (spec §13) for one Kokkos backend into a prefix.
# Used by the CUDA, HIP and SYCL compile-only CI jobs and the self-hosted GPU job; the OpenMP job uses
# the Spack environment config/spack-ghci.yaml instead.
#
#   ci/install-deps.sh <openmp|cuda|hip|sycl> <prefix>
#
# SPHIROS_DEPS selects components (default: "kokkos arborx pdi cli11"), e.g. SPHIROS_DEPS=pdi.
#
# Expects on PATH: cmake >= 3.25.2, ninja, git, an MPI with headers, parallel HDF5, yaml-cpp
# (see ci/apt-packages.txt for Ubuntu 24.04), plus the backend compiler (nvcc, hipcc or icpx).
set -euo pipefail

backend=${1:?backend: openmp|cuda|hip|sycl}
prefix=$(realpath -m "${2:?prefix}")

# Pinned set A (spec §13). Change here and in config/spack-ghci.yaml together.
KOKKOS_VERSION=5.2.2
ARBORX_VERSION=v2.1
PDI_VERSION=1.13.0
CLI11_VERSION=v2.7.2

: "${CUDA_ARCH:=AMPERE86}"   # Kokkos_ARCH_<...> for CUDA builds
: "${HIP_ARCH:=AMD_GFX90A}"  # Kokkos_ARCH_<...> for HIP builds
jobs=$(nproc)
: "${SPHIROS_DEPS:=kokkos arborx pdi cli11}"
want() { [[ " $SPHIROS_DEPS " == *" $1 "* ]]; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

fetch() { git clone -q --depth 1 --branch "$2" "$1" "$work/$3"; }

kokkos_opts=(-DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_EXTENSIONS=OFF -DKokkos_ENABLE_SERIAL=ON)
case "$backend" in
  openmp) kokkos_cxx=${CXX:-g++}
          kokkos_opts+=(-DKokkos_ENABLE_OPENMP=ON) ;;
  cuda)   kokkos_cxx="$prefix/bin/nvcc_wrapper"
          kokkos_opts+=(-DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_${CUDA_ARCH}=ON -DKokkos_ENABLE_CUDA_CONSTEXPR=OFF
                        -DCMAKE_CXX_COMPILER="$work/kokkos/bin/nvcc_wrapper") ;;
  hip)    kokkos_cxx=${CXX:-hipcc}
          kokkos_opts+=(-DKokkos_ENABLE_HIP=ON -DKokkos_ARCH_${HIP_ARCH}=ON) ;;
  sycl)   kokkos_cxx=${CXX:-icpx}
          kokkos_opts+=(-DKokkos_ENABLE_SYCL=ON -DKokkos_ARCH_INTEL_GEN=ON) ;;  # generic spir64 (JIT)
  *) echo "unknown backend '$backend'" >&2; exit 2 ;;
esac
[[ "$backend" == cuda ]] || kokkos_opts+=(-DCMAKE_CXX_COMPILER="$kokkos_cxx")

if want kokkos; then
echo "== Kokkos $KOKKOS_VERSION ($backend)"
fetch https://github.com/kokkos/kokkos.git "$KOKKOS_VERSION" kokkos
cmake -S "$work/kokkos" -B "$work/kokkos-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$prefix" "${kokkos_opts[@]}"
cmake --build "$work/kokkos-build" -j "$jobs"
cmake --install "$work/kokkos-build"
fi

if want arborx; then
echo "== ArborX $ARBORX_VERSION"
fetch https://github.com/arborx/ArborX.git "$ARBORX_VERSION" arborx
cmake -S "$work/arborx" -B "$work/arborx-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_CXX_COMPILER="$kokkos_cxx" \
      -DCMAKE_CXX_STANDARD=20 -DARBORX_ENABLE_MPI=ON
cmake --install "$work/arborx-build"
fi

if want pdi; then
echo "== PDI $PDI_VERSION (decl_hdf5 + mpi plugins, embedded paraconf/libyaml/spdlog)"
# The RPATH lets libpdi, libparaconf and the plugins (in lib/pdi/plugins_<version>) find the embedded
# libraries in lib/ and the HDF5 and MPI they were linked with, without LD_LIBRARY_PATH.
fetch https://github.com/pdidev/pdi.git "$PDI_VERSION" pdi
cmake -S "$work/pdi" -B "$work/pdi-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
      -DCMAKE_INSTALL_RPATH='$ORIGIN;$ORIGIN/../..' -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
      -DUSE_DEFAULT=AUTO -DBUILD_FORTRAN=OFF -DBUILD_PYTHON=OFF -DBUILD_TESTING=OFF -DBUILD_DOCUMENTATION=OFF \
      -DBUILD_BENCHMARKING=OFF -DBUILD_DECL_HDF5_PLUGIN=ON -DBUILD_HDF5_PARALLEL=ON -DBUILD_MPI_PLUGIN=ON \
      -DBUILD_DECL_NETCDF_PLUGIN=OFF -DBUILD_PYCALL_PLUGIN=OFF -DBUILD_SERIALIZE_PLUGIN=OFF \
      -DBUILD_SET_VALUE_PLUGIN=OFF -DBUILD_TRACE_PLUGIN=OFF -DBUILD_USER_CODE_PLUGIN=OFF -DBUILD_TIMER_PLUGIN=OFF \
      -DBUILD_JSON_PLUGIN=OFF
cmake --build "$work/pdi-build" -j "$jobs"
cmake --install "$work/pdi-build"
fi

if want cli11; then
echo "== CLI11 $CLI11_VERSION (header-only)"
fetch https://github.com/CLIUtils/CLI11.git "$CLI11_VERSION" cli11
cmake -S "$work/cli11" -B "$work/cli11-build" -G Ninja -DCMAKE_INSTALL_PREFIX="$prefix" \
      -DCLI11_BUILD_TESTS=OFF -DCLI11_BUILD_EXAMPLES=OFF -DCLI11_BUILD_DOCS=OFF
cmake --install "$work/cli11-build"
fi

echo "== done: $prefix"
