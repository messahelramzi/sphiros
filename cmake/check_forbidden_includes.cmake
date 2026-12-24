# Source scan for DEV-07 and the module dependency rules (spec §2). Runs as the sphiros_check_includes
# build step (src/CMakeLists.txt), so a violation stops the build; tests/standards checks the scan itself.
#   cmake -DSRC_DIR=<path to src> -P cmake/check_forbidden_includes.cmake
# Target links already forbid these dependencies, but a Spack view puts every header on one include
# path, so a forbidden #include could still compile. This scan catches it.
cmake_minimum_required(VERSION 3.25.2)

if(NOT SRC_DIR)
  message(FATAL_ERROR "check_forbidden_includes: pass -DSRC_DIR=<src>")
endif()

set(_extension_modules common eos kernels material_models)
set(_device_modules common particles eos kernels material_models neighbour_search ghosts spatial_solvers time_integrators)
set(_violations "")

file(GLOB_RECURSE _files RELATIVE "${SRC_DIR}" "${SRC_DIR}/*.hpp" "${SRC_DIR}/*.cpp" "${SRC_DIR}/*.h")
foreach(rel IN LISTS _files)
  string(REGEX MATCH "^[^/]+" module "${rel}")
  file(STRINGS "${SRC_DIR}/${rel}" lines REGEX "^[ \t]*#[ \t]*include")
  foreach(line IN LISTS lines)
    string(REGEX MATCH "[<\"]([^>\"]+)[>\"]" _m "${line}")
    set(inc "${CMAKE_MATCH_1}")
    set(rule "")
    if(module IN_LIST _extension_modules AND inc MATCHES "^yaml-cpp/")
      set(rule "DEV-07: extension-type headers never include yaml-cpp")
    elseif(NOT module STREQUAL "neighbour_search" AND inc MATCHES "^ArborX")
      set(rule "DEV-07: only neighbour_search includes ArborX")
    elseif(module IN_LIST _device_modules AND inc MATCHES "^(io|input)/")
      set(rule "spec §2: no device-side module includes io or input")
    endif()
    if(rule)
      list(APPEND _violations "src/${rel}: #include ${inc}  (${rule})")
    endif()
  endforeach()
endforeach()

if(_violations)
  list(JOIN _violations "\n  " _text)
  message(FATAL_ERROR "Forbidden includes found:\n  ${_text}")
endif()
list(LENGTH _files _n)
message(STATUS "check_forbidden_includes: ${_n} files scanned, no violations")
