# Drives sphiros_fail_if_cuda_constexpr() without a CUDA Kokkos: cmake -DENABLED=<bool> -P <this file>
cmake_minimum_required(VERSION 3.25.2)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/../../cmake")
include(SPHirosKokkosChecks)
sphiros_fail_if_cuda_constexpr(${ENABLED})
message(STATUS "relaxed constexpr check passed")
