#!/usr/bin/env bash
# Builds SPHiros for CUDA and runs the full test suite on the local GPU (spec §13). This is the
# documented way to run the GPU suites by hand until the self-hosted runner exists; the GPU workflow
# (.github/workflows/gpu.yml) calls the same script.
#
#   ci/run-gpu-tests.sh [deps-prefix] [build-dir]
#
# deps-prefix (default ../sphiros-deps-cuda) holds Kokkos/ArborX/PDI/CLI11 from ci/install-deps.sh cuda;
# it is (re)built when missing or when ci/install-deps.sh changes. Set CUDA_ARCH (default AMPERE86) to
# the Kokkos_ARCH_<...> name of your GPU. Needs the same host packages as ci/install-deps.sh, an NVIDIA
# driver and CUDA >= 12.2.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
deps=$(realpath -m "${1:-$repo/../sphiros-deps-cuda}")
build=$(realpath -m "${2:-$repo/build-gpu}")
export CUDA_ARCH=${CUDA_ARCH:-AMPERE86}

stamp="$deps/.stamp-$(sha256sum "$repo/ci/install-deps.sh" | cut -c1-16)-$CUDA_ARCH"
if [[ ! -f "$stamp" ]]; then
  rm -rf "$deps"
  "$repo/ci/install-deps.sh" cuda "$deps"
  touch "$stamp"
fi

cmake -S "$repo" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER="$deps/bin/nvcc_wrapper" -DCMAKE_PREFIX_PATH="$deps" -DSPHIROS_ENABLE_DOCS=OFF \
      -DSPHIROS_VALIDATION=regression  # CI runs the validation gates as a non-regression check only
cmake --build "$build" -j "$(nproc)"
ctest --test-dir "$build" --output-on-failure
