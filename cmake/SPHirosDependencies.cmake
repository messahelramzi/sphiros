# Finds SPHIROS' dependencies at their minimum versions (spec §13) and runs the toolchain checks.
# The exact versions CI builds are pinned in config/spack-ghci.yaml; none is lower than these minimums.

include(SPHirosKokkosChecks)

find_package(MPI REQUIRED COMPONENTS CXX)

# Kokkos >= 5.2: C++20, NVCC >= 12.2, ROCm >= 6.2, oneAPI >= 2024.2.1 (Kokkos enforces its own floors).
find_package(Kokkos 5.2 REQUIRED CONFIG)
sphiros_check_kokkos()

# Kokkos links CUDA::cudart, but nvcc reports the CUDA library directory as an implicit link directory,
# which CMake leaves out of RPATHs: add it, so that the executables find libcudart without
# LD_LIBRARY_PATH, in the build tree and installed.
if("CUDA" IN_LIST Kokkos_DEVICES)
  find_package(CUDAToolkit REQUIRED)
  list(APPEND CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
  list(APPEND CMAKE_INSTALL_RPATH "${CUDAToolkit_LIBRARY_DIR}")
endif()

# ArborX >= 2.1 (its config uses SameMajorVersion), built with MPI for DistributedTree (ADR 0009).
find_package(ArborX 2.1 REQUIRED CONFIG)
if(NOT ARBORX_ENABLE_MPI)
  message(FATAL_ERROR "ArborX ${ArborX_VERSION} was built without MPI; SPHIROS needs ArborX::DistributedTree (ADR 0009)")
endif()

# PDI >= 1.13 with the decl_hdf5 and mpi plugins (ADR 0007). The plugins are loaded at run time, from
# PDI_PLUGIN_PATH, then from the plugin_path of io's PDI configuration, then next to libpdi. Spack
# installs each plugin in its own prefix, so the directories found here go into that plugin_path:
# sphiros then runs without PDI_PLUGIN_PATH or LD_LIBRARY_PATH.
find_package(PDI 1.13 REQUIRED COMPONENTS C)
set(SPHIROS_PDI_PLUGIN_PATH "" CACHE STRING
    "Directories holding the PDI decl_hdf5 and mpi plugins (found when empty; written into io's PDI configuration)")
if(NOT SPHIROS_PDI_PLUGIN_PATH)
  get_target_property(_sphiros_libpdi PDI::PDI_C LOCATION)
  get_filename_component(_sphiros_libpdi_dir "${_sphiros_libpdi}" DIRECTORY)
  set(_sphiros_plugin_dirs "")
  foreach(_plugin IN ITEMS decl_hdf5 mpi)
    find_library(SPHIROS_PDI_${_plugin}_PLUGIN NAMES pdi_${_plugin}_plugin NO_CACHE
                 HINTS "${_sphiros_libpdi_dir}/pdi/plugins_${PDI_VERSION}" ENV PDI_PLUGIN_PATH
                 PATH_SUFFIXES lib lib/pdi/plugins_${PDI_VERSION} lib64)
    if(NOT SPHIROS_PDI_${_plugin}_PLUGIN)
      message(FATAL_ERROR "The PDI ${_plugin} plugin (libpdi_${_plugin}_plugin.so) is not found; "
                          "add its prefix to CMAKE_PREFIX_PATH or set SPHIROS_PDI_PLUGIN_PATH")
    endif()
    get_filename_component(_dir "${SPHIROS_PDI_${_plugin}_PLUGIN}" REALPATH)
    get_filename_component(_dir "${_dir}" DIRECTORY)
    list(APPEND _sphiros_plugin_dirs "${_dir}")
  endforeach()
  list(REMOVE_DUPLICATES _sphiros_plugin_dirs)
  set(SPHIROS_PDI_PLUGIN_PATH "${_sphiros_plugin_dirs}" CACHE STRING
      "Directories holding the PDI decl_hdf5 and mpi plugins (found when empty; written into io's PDI configuration)"
      FORCE)
endif()

# HDF5 >= 1.10.7, parallel: io writes the VTKHDF skeleton and reads VTKHDF files through the HDF5 C API
# (ADR 0007, ADR 0010).
set(HDF5_PREFER_PARALLEL TRUE)
find_package(HDF5 1.10.7 REQUIRED COMPONENTS C)
if(NOT HDF5_IS_PARALLEL)
  message(FATAL_ERROR "HDF5 ${HDF5_VERSION} is not a parallel build; SPHIROS needs parallel HDF5 (spec §11)")
endif()

find_package(yaml-cpp 0.8 REQUIRED)
find_package(CLI11 2.7 REQUIRED)

message(STATUS "SPHIROS dependencies: Kokkos ${Kokkos_VERSION} (${Kokkos_DEVICES}), ArborX ${ArborX_VERSION}, "
               "PDI ${PDI_VERSION} (plugins in ${SPHIROS_PDI_PLUGIN_PATH}), HDF5 ${HDF5_VERSION}, yaml-cpp ${yaml-cpp_VERSION}, CLI11 ${CLI11_VERSION}")
