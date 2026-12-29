# Module targets and their dependency rules. Dependencies point inward; no device-side
# module links `io` or `input`; only `neighbour_search` links ArborX; `eos`, `kernels` and
# `material_models` link neither yaml-cpp nor ArborX (DEV-07, also enforced by the
# sphiros_check_includes build step below).
#
# Every module is a target `sphiros_<module>` with alias `SPHIROS::<module>`: INTERFACE (header-only) by
# default, STATIC when it has SOURCES (host modules); headers are included as "<module>/<header>.hpp".

sphiros_write_config_header("${CMAKE_CURRENT_BINARY_DIR}/include")

function(sphiros_add_module name)
  cmake_parse_arguments(ARG "" "" "LINKS;SOURCES" ${ARGN})
  if(ARG_SOURCES)
    add_library(sphiros_${name} STATIC ${ARG_SOURCES})
    set(_scope PUBLIC)
  else()
    add_library(sphiros_${name} INTERFACE)
    set(_scope INTERFACE)
  endif()
  add_library(SPHIROS::${name} ALIAS sphiros_${name})
  target_include_directories(sphiros_${name} ${_scope}
    "${PROJECT_SOURCE_DIR}/src" "${CMAKE_CURRENT_BINARY_DIR}/include")
  target_compile_features(sphiros_${name} ${_scope} cxx_std_20)
  if(ARG_LINKS)
    target_link_libraries(sphiros_${name} ${_scope} ${ARG_LINKS})
  endif()
endfunction()

# `common` is the leaf every module may use: Real, small tensor values, TypeList and TypeTable.
sphiros_add_module(common LINKS Kokkos::kokkos)

# Depend only on Kokkos and `common`.
sphiros_add_module(particles LINKS SPHIROS::common)
sphiros_add_module(eos LINKS SPHIROS::common)
sphiros_add_module(kernels LINKS SPHIROS::common)
sphiros_add_module(material_models LINKS SPHIROS::common SPHIROS::eos)

# Neighbour search owns ArborX (BVH and DistributedTree).
sphiros_add_module(neighbour_search LINKS SPHIROS::particles ArborX::ArborX MPI::MPI_CXX)
sphiros_add_module(ghosts LINKS SPHIROS::particles SPHIROS::neighbour_search MPI::MPI_CXX)

sphiros_add_module(spatial_solvers LINKS
  SPHIROS::particles SPHIROS::eos SPHIROS::material_models SPHIROS::kernels
  SPHIROS::neighbour_search SPHIROS::ghosts)

# Sees only `particles` and the rate-evaluation interface.
sphiros_add_module(time_integrators LINKS SPHIROS::particles)

# Host-side modules.
sphiros_add_module(io SOURCES io/vtkhdf_reader.cpp io/vtkhdf_writer.cpp LINKS
  SPHIROS::particles PDI::PDI_C HDF5::HDF5 MPI::MPI_CXX)
list(JOIN SPHIROS_PDI_PLUGIN_PATH "', '" _sphiros_plugin_path_yaml)
set_property(SOURCE io/vtkhdf_writer.cpp APPEND PROPERTY COMPILE_DEFINITIONS
             "SPHIROS_PDI_PLUGIN_PATH=\"['${_sphiros_plugin_path_yaml}']\"")
sphiros_add_module(input SOURCES input/parse.cpp LINKS
  SPHIROS::particles SPHIROS::eos SPHIROS::material_models SPHIROS::kernels yaml-cpp::yaml-cpp)
sphiros_add_module(driver LINKS
  SPHIROS::particles SPHIROS::eos SPHIROS::material_models SPHIROS::kernels SPHIROS::neighbour_search
  SPHIROS::ghosts SPHIROS::spatial_solvers SPHIROS::time_integrators SPHIROS::io SPHIROS::input
  CLI11::CLI11 MPI::MPI_CXX)

# One translation unit per built kernel instantiates its run (run_simulation.hpp), so the kernels compile
# in parallel and no single compiler holds every instantiation.
set(_sphiros_run_sources "")
foreach(kernel IN LISTS SPHIROS_KERNELS)
  set(SPHIROS_RUN_KERNEL ${kernel})
  configure_file(run_kernel.cpp.in ${CMAKE_CURRENT_BINARY_DIR}/run_kernels/run_${kernel}.cpp @ONLY)
  list(APPEND _sphiros_run_sources ${CMAKE_CURRENT_BINARY_DIR}/run_kernels/run_${kernel}.cpp)
endforeach()
add_executable(sphiros sphiros.cpp ${_sphiros_run_sources})
target_include_directories(sphiros PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(sphiros PRIVATE SPHIROS::driver)
# The installed sphiros keeps the RPATH to every library it links outside the build tree (the
# dependencies' own RPATHs, set by Spack, find theirs).
set_target_properties(sphiros PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)
install(TARGETS sphiros RUNTIME)

# DEV-07 scan as part of every build: a forbidden #include stops `cmake --build`, not only ctest.
# (One Spack view puts every header on the same include path, so target links alone cannot catch it.)
add_custom_target(sphiros_check_includes ALL
  COMMAND ${CMAKE_COMMAND} -DSRC_DIR=${PROJECT_SOURCE_DIR}/src -P ${PROJECT_SOURCE_DIR}/cmake/check_forbidden_includes.cmake
  COMMENT "Checking module include rules (DEV-07)"
  VERBATIM)
add_dependencies(sphiros sphiros_check_includes)
