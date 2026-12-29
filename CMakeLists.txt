# SPHIROS top-level build. Module layout and dependency rules: src/CMakeLists.txt.
# Version policy: CMake declares minimums; CI builds the exact pinned set in config/spack-ghci.yaml.
cmake_minimum_required(VERSION 3.25.2) # 3.25.2: C++20 in the CUDA language (Kokkos 5)
project(SPHIROS VERSION 0.1.0
        DESCRIPTION "Smoothed Particle Hydrodynamics for InteRactions On KokkoS"
        LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

# --- Options -------------------------------------------------------------------------------------
set(SPHIROS_DIMENSIONS "1;2;3" CACHE STRING "Spatial dimensions to instantiate (subset of 1;2;3)")
# Every kernel type of src/kernels/kernel_types.hpp (startup.hpp checks the two lists agree).
set(SPHIROS_ALL_KERNELS Gaussian CubicSpline QuarticSpline QuinticSpline WendlandC2 WendlandC4 WendlandC6 Sinc)
set(SPHIROS_KERNELS "${SPHIROS_ALL_KERNELS}" CACHE STRING "Kernel types to instantiate (subset of SPHIROS_ALL_KERNELS)")
set(SPHIROS_TYPE_CAPACITY 8 CACHE STRING "Instances per EOS / material-model type in one Simulation")
option(SPHIROS_ENABLE_GPU_AWARE_MPI "Pass device buffers directly to MPI in the halo exchange" OFF)
option(SPHIROS_ENABLE_TESTS "Build the C++ unit and integration tests" ON)
option(SPHIROS_ENABLE_DOCS "Add the documentation targets doc (HTML) and doc_pdf (docs/CMakeLists.txt)" ON)
option(SPHIROS_COVERAGE "Compile with --coverage (GCC) and add the target coverage (cmake/SPHirosCoverage.cmake)" OFF)
# OpenMP threads per process of the tests that run simulations (examples, restarts, ranks); each
# reserves its ranks × threads cores (PROCESSORS), so ctest -j <cores> runs fewer at once. In a
# coverage build, whose slower code otherwise outlasts their timeouts, a quarter of the cores (their
# 4 ranks then fill the machine); 1 elsewhere.
if(SPHIROS_COVERAGE)
  include(ProcessorCount)
  ProcessorCount(_sphiros_cores)
  math(EXPR _sphiros_test_threads "${_sphiros_cores} / 4")
  if(_sphiros_test_threads LESS 1)
    set(_sphiros_test_threads 1)
  endif()
else()
  set(_sphiros_test_threads 1)
endif()
set(SPHIROS_TEST_THREADS ${_sphiros_test_threads} CACHE STRING
    "OpenMP threads per process of the tests that run simulations (each reserves ranks x threads cores)")
set(SPHIROS_COVERAGE_REPORT "${PROJECT_BINARY_DIR}/coverage/html" CACHE PATH
    "The coverage report the target doc copies into its HTML as coverage/, when it exists")

include(SPHirosOptions)
sphiros_validate_options()

# --- Dependencies (minimum versions) ---------------------------------------------------
include(SPHirosDependencies)

# --- Coverage (SPHIROS_COVERAGE, GCC) ------------------------------------------------------------
if(SPHIROS_COVERAGE)
  include(SPHirosCoverage)
  sphiros_enable_coverage()
endif()

# Copy the examples folder to the build directory
file(COPY ${CMAKE_SOURCE_DIR}/examples DESTINATION ${CMAKE_BINARY_DIR})

add_subdirectory(src)

if(SPHIROS_ENABLE_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(SPHIROS_COVERAGE)
  sphiros_add_coverage_target()
endif()

# --- Documentation -------------------------------------------------------------------------------
if(SPHIROS_ENABLE_DOCS)
  add_subdirectory(docs)
endif()
