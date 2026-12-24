# Build-rule tests (spec §2, §13; docs/standards/device-code.md).
# The DEV-07 scan over the real src/ runs as the sphiros_check_includes build step (src/CMakeLists.txt);
# these tests check that the scan itself rejects what it must.

# The scan must reject an eos header that includes yaml-cpp, and one that includes ArborX.
set(_fixture_src ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/forbidden_include/src)
set(_scan ${PROJECT_SOURCE_DIR}/cmake/check_forbidden_includes.cmake)
add_test(NAME dev07_scan_rejects_yaml_in_eos
  COMMAND ${CMAKE_COMMAND} -DSRC_DIR=${_fixture_src} -P ${_scan})
set_tests_properties(dev07_scan_rejects_yaml_in_eos PROPERTIES
  PASS_REGULAR_EXPRESSION "src/eos/bad_eos.hpp: #include yaml-cpp/yaml.h")
add_test(NAME dev07_scan_rejects_arborx_in_eos
  COMMAND ${CMAKE_COMMAND} -DSRC_DIR=${_fixture_src} -P ${_scan})
set_tests_properties(dev07_scan_rejects_arborx_in_eos PROPERTIES
  PASS_REGULAR_EXPRESSION "src/eos/bad_eos_arborx.hpp: #include ArborX.hpp")

# Relaxed constexpr ON must stop configuration with a message naming the option; OFF must pass.
add_test(NAME cuda_constexpr_on_is_rejected
  COMMAND ${CMAKE_COMMAND} -DENABLED=TRUE -P ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_constexpr.cmake)
set_tests_properties(cuda_constexpr_on_is_rejected PROPERTIES
  PASS_REGULAR_EXPRESSION "Kokkos_ENABLE_CUDA_CONSTEXPR=ON")
add_test(NAME cuda_constexpr_off_is_accepted
  COMMAND ${CMAKE_COMMAND} -DENABLED=FALSE -P ${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_constexpr.cmake)
