# SPHiros top-level build. Module layout and dependency rules: .scratch/sphiros-architecture/spec.md §2.
# Version policy (spec §13): CMake declares minimums; CI builds the exact pinned set in config/spack-ghci.yaml.
cmake_minimum_required(VERSION 3.25.2) # 3.25.2: C++20 in the CUDA language (Kokkos 5)
project(SPHiros VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

# --- Options -------------------------------------------------------------------------------------
set(SPHIROS_DIMENSIONS "1;2;3" CACHE STRING "Spatial dimensions to instantiate (subset of 1;2;3), ADR 0005")
set(SPHIROS_KERNELS "Gaussian;CubicSpline" CACHE STRING "Kernel types to instantiate, ADR 0004")
set(SPHIROS_TYPE_CAPACITY 8 CACHE STRING "Instances per EOS / material-model type in one Simulation, ADR 0004")
option(SPHIROS_ENABLE_GPU_AWARE_MPI "Pass device buffers directly to MPI in the halo exchange (ADR 0009)" OFF)
option(SPHIROS_ENABLE_TESTS "Build the C++ unit and integration tests" ON)
option(SPHIROS_ENABLE_DOCS "Add the documentation targets doc (HTML) and doc_pdf (docs/CMakeLists.txt)" ON)

include(SPHirosOptions)
sphiros_validate_options()

# --- Dependencies (minimum versions, spec §13) ---------------------------------------------------
include(SPHirosDependencies)

# --- Coverage (Debug, GCC/Clang) -----------------------------------------------------------------
if(CMAKE_BUILD_TYPE STREQUAL "Debug" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(--coverage)
  add_link_options(--coverage)
endif()

# Copy the examples folder to the build directory
file(COPY ${CMAKE_SOURCE_DIR}/examples DESTINATION ${CMAKE_BINARY_DIR})

add_subdirectory(src)

if(SPHIROS_ENABLE_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# --- Documentation -------------------------------------------------------------------------------
if(SPHIROS_ENABLE_DOCS)
  add_subdirectory(docs)
endif()
