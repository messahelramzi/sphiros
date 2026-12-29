# Line and function coverage of src/ by the C++ tests (SPHIROS_COVERAGE=ON): GCC's --coverage, gcov and
# lcov. Target:
#   coverage   zeroes the counters, runs ctest -LE "validation|slow", writes <build>/coverage/coverage.info and
#              the HTML report <build>/coverage/html/index.html (SPHIROS_COVERAGE_REPORT, which the
#              target doc publishes in the documentation as coverage/), and beside it badge.json,
#              the line percentage as a shields.io endpoint (cmake/SPHirosCoverageBadge.cmake)
# Left out: the validation gates, which measure the numerics, and the tests labelled slow, the long
# simulation runs (the 2D Sedov example, the 3D restarts, Sod and the explosive against water on 2 and
# 4 ranks): instrumented, with Kokkos's bounds checks, they run ~15 times slower than optimised and
# outlast their timeouts, while the shorter runs execute the same driver, output and restart code.
# CI's Release job runs them.
# Needs lcov and genhtml (lcov 2, in config/spack-ghci.yaml) and the gcov of the compiler.

# Compiles and links everything after this call with --coverage, at -O1, and with plain (not atomic)
# counter updates: with OpenMP, GCC updates them atomically by default and the threads of a kernel
# contend for the same counters, which made the example runs slower with more threads and outlast
# their timeouts. Racing updates can miscount a hot line, never mark a run line as missed. -O1 keeps
# the line counts, but for inlined functions, which count in their callers.
macro(sphiros_enable_coverage)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "SPHIROS_COVERAGE needs GCC (gcov), the compiler is ${CMAKE_CXX_COMPILER_ID}")
  endif()
  if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(WARNING "SPHIROS_COVERAGE with CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}: use Debug, the "
                    "coverage build sets its own optimisation (-O1)")
  endif()
  add_compile_options(--coverage -fprofile-update=single -O1)
  add_link_options(--coverage)
endmacro()

# The target coverage (above).
function(sphiros_add_coverage_target)
  string(REGEX MATCH "^[0-9]+" _major "${CMAKE_CXX_COMPILER_VERSION}")
  # The gcov of the compiler's own version: another one reads its counter files wrongly.
  find_program(SPHIROS_GCOV NAMES gcov-${_major} gcov DOC "gcov of the C++ compiler, for lcov")
  find_program(SPHIROS_LCOV lcov)
  find_program(SPHIROS_GENHTML genhtml)
  if(NOT SPHIROS_GCOV OR NOT SPHIROS_LCOV OR NOT SPHIROS_GENHTML OR NOT SPHIROS_ENABLE_TESTS)
    message(STATUS "SPHIROS: target coverage skipped (needs the tests, lcov, genhtml and gcov-${_major})")
    return()
  endif()
  include(ProcessorCount)
  ProcessorCount(_jobs)
  if(_jobs EQUAL 0)
    set(_jobs 1)
  endif()
  set(_out ${PROJECT_BINARY_DIR}/coverage)
  # lcov 2 stops on what lcov 1 warned about: gcov's mismatched end lines of templates and lambdas, the
  # inconsistent block and line counts of optimised code (-O1, a block's count set to zero when gcov
  # marks it unexecuted), and a pattern that matched nothing.
  set(_lcov ${SPHIROS_LCOV} --gcov-tool ${SPHIROS_GCOV} --rc geninfo_unexecuted_blocks=1
            --ignore-errors mismatch,mismatch,inconsistent,inconsistent,unused,unused --quiet)
  add_custom_target(coverage
    COMMAND ${SPHIROS_LCOV} --zerocounters --directory ${PROJECT_BINARY_DIR} --quiet
    # One OpenMP thread for the unit tests, which fill the cores side by side; the simulation runs take
    # SPHIROS_TEST_THREADS per rank (4 here) and reserve those cores, so fewer of them run at once.
    COMMAND ${CMAKE_COMMAND} -E env OMP_NUM_THREADS=1
            ${CMAKE_CTEST_COMMAND} --test-dir ${PROJECT_BINARY_DIR} -j ${_jobs} -LE "validation|slow" --output-on-failure
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_out}
    COMMAND ${_lcov} --capture --directory ${PROJECT_BINARY_DIR} --base-directory ${PROJECT_SOURCE_DIR}
            --include ${PROJECT_SOURCE_DIR}/src/* --output-file ${_out}/coverage.info
    COMMAND ${CMAKE_COMMAND} -E rm -rf ${SPHIROS_COVERAGE_REPORT}
    COMMAND ${SPHIROS_GENHTML} ${_out}/coverage.info --synthesize-missing --ignore-errors unused,source,inconsistent,inconsistent
            --prefix ${PROJECT_SOURCE_DIR} --title "SPHIROS ${PROJECT_VERSION}" --legend --quiet
            --output-directory ${SPHIROS_COVERAGE_REPORT}
    COMMAND ${SPHIROS_LCOV} --summary ${_out}/coverage.info --ignore-errors unused,inconsistent
    # The README's coverage badge: the line percentage as a shields.io endpoint, beside the report.
    COMMAND ${CMAKE_COMMAND} -DINFO=${_out}/coverage.info -DOUT=${SPHIROS_COVERAGE_REPORT}/badge.json
            -P ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/SPHirosCoverageBadge.cmake
    WORKING_DIRECTORY ${PROJECT_BINARY_DIR}
    COMMENT "Coverage of src/ by the tests: ${SPHIROS_COVERAGE_REPORT}/index.html"
    VERBATIM)
endfunction()
