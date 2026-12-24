# Finds SPHiros' dependencies at their minimum versions (spec §13) and runs the toolchain checks.
# The exact versions CI builds are pinned in config/spack-ghci.yaml; none is lower than these minimums.

include(SPHirosKokkosChecks)

find_package(MPI REQUIRED COMPONENTS CXX)

# Kokkos >= 5.2: C++20, NVCC >= 12.2, ROCm >= 6.2, oneAPI >= 2024.2.1 (Kokkos enforces its own floors).
find_package(Kokkos 5.2 REQUIRED CONFIG)
sphiros_check_kokkos()

# ArborX >= 2.1 (its config uses SameMajorVersion), built with MPI for DistributedTree (ADR 0009).
find_package(ArborX 2.1 REQUIRED CONFIG)
if(NOT ARBORX_ENABLE_MPI)
  message(FATAL_ERROR "ArborX ${ArborX_VERSION} was built without MPI; SPHiros needs ArborX::DistributedTree (ADR 0009)")
endif()

# PDI >= 1.13 with the decl_hdf5 and mpi plugins (ADR 0007). The plugins are loaded at run time.
find_package(PDI 1.13 REQUIRED COMPONENTS C)

# HDF5 >= 1.10.7, parallel: io writes the VTKHDF skeleton through the HDF5 C API (ADR 0007).
set(HDF5_PREFER_PARALLEL TRUE)
find_package(HDF5 1.10.7 REQUIRED COMPONENTS C)
if(NOT HDF5_IS_PARALLEL)
  message(FATAL_ERROR "HDF5 ${HDF5_VERSION} is not a parallel build; SPHiros needs parallel HDF5 (spec §11)")
endif()

find_package(yaml-cpp 0.8 REQUIRED)
find_package(CLI11 2.7 REQUIRED)

# meshio input through a single embedded Python interpreter (ADR 0007).
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED CONFIG)

message(STATUS "SPHiros dependencies: Kokkos ${Kokkos_VERSION} (${Kokkos_DEVICES}), ArborX ${ArborX_VERSION}, "
               "PDI ${PDI_VERSION}, HDF5 ${HDF5_VERSION}, yaml-cpp ${yaml-cpp_VERSION}, CLI11 ${CLI11_VERSION}, "
               "pybind11 ${pybind11_VERSION}")
