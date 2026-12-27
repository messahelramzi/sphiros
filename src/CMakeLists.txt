# Module targets and their dependency rules (spec §2). Dependencies point inward; no device-side
# module links `io` or `input`; only `neighbour_search` links ArborX; `eos`, `kernels` and
# `material_models` link neither yaml-cpp nor ArborX (DEV-07, also enforced by the
# sphiros_check_includes build step below).
#
# Every module is a target `sphiros_<module>` with alias `SPHiros::<module>`: INTERFACE (header-only) by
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
  add_library(SPHiros::${name} ALIAS sphiros_${name})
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
sphiros_add_module(particles LINKS SPHiros::common)
sphiros_add_module(eos LINKS SPHiros::common)
sphiros_add_module(kernels LINKS SPHiros::common)
sphiros_add_module(material_models LINKS SPHiros::common SPHiros::eos)

# Neighbour search owns ArborX (BVH and DistributedTree).
sphiros_add_module(neighbour_search LINKS SPHiros::particles ArborX::ArborX MPI::MPI_CXX)
sphiros_add_module(ghosts LINKS SPHiros::particles SPHiros::neighbour_search MPI::MPI_CXX)

sphiros_add_module(spatial_solvers LINKS
  SPHiros::particles SPHiros::eos SPHiros::material_models SPHiros::kernels
  SPHiros::neighbour_search SPHiros::ghosts)

# Sees only `particles` and the rate-evaluation interface (ADR 0001, ticket 16).
sphiros_add_module(time_integrators LINKS SPHiros::particles)

# Host-side modules.
sphiros_add_module(io SOURCES io/vtkhdf_reader.cpp io/vtkhdf_writer.cpp LINKS
  SPHiros::particles PDI::PDI_C HDF5::HDF5 MPI::MPI_CXX)
list(JOIN SPHIROS_PDI_PLUGIN_PATH "', '" _sphiros_plugin_path_yaml)
set_property(SOURCE io/vtkhdf_writer.cpp APPEND PROPERTY COMPILE_DEFINITIONS
             "SPHIROS_PDI_PLUGIN_PATH=\"['${_sphiros_plugin_path_yaml}']\"")
sphiros_add_module(input SOURCES input/parse.cpp LINKS
  SPHiros::particles SPHiros::eos SPHiros::material_models SPHiros::kernels yaml-cpp::yaml-cpp)
sphiros_add_module(driver LINKS
  SPHiros::particles SPHiros::eos SPHiros::material_models SPHiros::kernels SPHiros::neighbour_search
  SPHiros::ghosts SPHiros::spatial_solvers SPHiros::time_integrators SPHiros::io SPHiros::input
  CLI11::CLI11 MPI::MPI_CXX)

add_executable(sphiros sphiros.cpp)
target_link_libraries(sphiros PRIVATE SPHiros::driver)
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
