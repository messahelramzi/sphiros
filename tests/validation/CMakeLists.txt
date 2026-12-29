# The Python validation suite (14 and 19): pytest with numpy and h5py, run by
# SPHIROS_TEST_PYTHON (see tests/io/CMakeLists.txt; CI sets it in the Release job). The exact-solver
# tests (Riemann, Sedov) are quick and unlabelled; the 1D and 2D gates run the resolution ladders (about
# three and four minutes on 16 OpenMP threads) against the built sphiros (build it first) and carry
# the label `validation`:
#   ctest -L validation     runs the gates;   ctest -LE validation   leaves them out.
# SPHIROS_VALIDATION=regression (CI) makes the gates a non-regression check: the coarsest rung of each
# gated run only, against its stored values, in about a minute per suite; the order gates are skipped.
set(SPHIROS_VALIDATION "full" CACHE STRING
    "Validation gates: full (the resolution ladders, every gate) or regression (the coarsest rungs, the regression gates)")
set_property(CACHE SPHIROS_VALIDATION PROPERTY STRINGS full regression)
if(NOT SPHIROS_VALIDATION MATCHES "^(full|regression)$")
  message(FATAL_ERROR "SPHIROS_VALIDATION must be full or regression, not '${SPHIROS_VALIDATION}'")
endif()
if(SPHIROS_VALIDATION STREQUAL "regression")
  set(gate_timeouts 600 600 600 600)
else()
  set(gate_timeouts 7200 7200 7200 7200)  # 1D: case 07 (water cavitation) takes ~17 min of it
endif()
list(GET gate_timeouts 0 timeout_1d)
list(GET gate_timeouts 1 timeout_2d)
list(GET gate_timeouts 2 timeout_viscous)
list(GET gate_timeouts 3 timeout_kernels)
# The gates run alone (RUN_SERIAL): each sphiros run takes every core with OpenMP, and beside other
# tests under ctest -j the threads oversubscribe the cores, 50 times slower (2.5 min for a 3 s run).
if(SPHIROS_TEST_PYTHON)
  execute_process(COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${SPHIROS_TEST_PYTHONPATH}
                          ${SPHIROS_TEST_PYTHON} -c "import pytest, h5py, numpy"
                  RESULT_VARIABLE sphiros_pytest_missing OUTPUT_QUIET ERROR_QUIET)
endif()
if(SPHIROS_TEST_PYTHON AND NOT sphiros_pytest_missing)
  # pytest with the environment the suite needs; SPHIROS_VALIDATION_DIR, set per test, holds its cached runs.
  set(pytest_env ${CMAKE_COMMAND} -E env PYTHONPATH=${SPHIROS_TEST_PYTHONPATH} PYTHONDONTWRITEBYTECODE=1
                 SPHIROS_EXE=$<TARGET_FILE:sphiros> SPHIROS_VALIDATION=${SPHIROS_VALIDATION})
  set(pytest_cmd ${SPHIROS_TEST_PYTHON} -P -s -m pytest -q -p no:cacheprovider)
  set(pytest ${pytest_env} SPHIROS_VALIDATION_DIR=${CMAKE_CURRENT_BINARY_DIR}/runs_1d ${pytest_cmd})
  add_test(NAME validation_exact_riemann COMMAND ${pytest} test_riemann.py test_riemann_eos.py WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME validation_exact_sedov COMMAND ${pytest} test_sedov.py WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME validation_1d_gates COMMAND ${pytest} test_gates_1d.py WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(validation_1d_gates PROPERTIES LABELS validation TIMEOUT ${timeout_1d} RUN_SERIAL TRUE)
  add_test(NAME validation_2d_gates
           COMMAND ${pytest_env} SPHIROS_VALIDATION_DIR=${CMAKE_CURRENT_BINARY_DIR}/runs_2d ${pytest_cmd} test_gates_2d.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(validation_2d_gates PROPERTIES LABELS validation TIMEOUT ${timeout_2d} RUN_SERIAL TRUE)
  # Every kernel on the 1D Sod shock tube and the 2D Sedov blast.
  add_test(NAME validation_kernel_gates
           COMMAND ${pytest_env} SPHIROS_VALIDATION_DIR=${CMAKE_CURRENT_BINARY_DIR}/runs_kernels ${pytest_cmd} test_gates_kernels.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(validation_kernel_gates PROPERTIES LABELS validation TIMEOUT ${timeout_kernels} RUN_SERIAL TRUE)
  # Navier–Stokes: shear layer, Couette and Taylor–Green.
  add_test(NAME validation_viscous_gates
           COMMAND ${pytest_env} SPHIROS_VALIDATION_DIR=${CMAKE_CURRENT_BINARY_DIR}/runs_viscous ${pytest_cmd} test_gates_viscous.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(validation_viscous_gates PROPERTIES LABELS validation TIMEOUT ${timeout_viscous} RUN_SERIAL TRUE)
else()
  message(STATUS "SPHIROS: Python validation suite skipped (SPHIROS_TEST_PYTHON needs pytest, numpy and h5py)")
endif()

# examples/sod.yaml and explosive_water.yaml on 2 and 4 ranks against 1 rank, to round-off (18).
add_executable(sod_ranks sod_ranks.cpp)
target_link_libraries(sod_ranks PRIVATE sphiros_mpi_gtest_main SPHIROS::driver)
target_compile_definitions(sod_ranks PRIVATE SPHIROS_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
foreach(n 2 4)
  math(EXPR cores "${n} * ${SPHIROS_TEST_THREADS}")  # n ranks of SPHIROS_TEST_THREADS threads
  add_test(NAME sod_ranks_${n} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${n} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:sod_ranks>)
  set_tests_properties(sod_ranks_${n} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=${SPHIROS_TEST_THREADS};OMP_PROC_BIND=false" PROCESSORS ${cores} TIMEOUT 300
                       LABELS slow)
  # Validation case 05, JWL against Tait water: mixed EOS types across the rank boundaries.
  add_test(NAME explosive_water_ranks_${n} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${n} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:sod_ranks>)
  set_tests_properties(explosive_water_ranks_${n} PROPERTIES
    ENVIRONMENT "OMP_NUM_THREADS=${SPHIROS_TEST_THREADS};OMP_PROC_BIND=false;SPHIROS_RANKS_INPUT=${PROJECT_SOURCE_DIR}/examples/explosive_water.yaml"
    PROCESSORS ${cores} TIMEOUT 300 LABELS slow)
endforeach()
