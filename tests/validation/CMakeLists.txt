# The Python validation suite (spec §12, tickets 11, 14 and 19): pytest with numpy and h5py, run by
# SPHIROS_TEST_PYTHON (see tests/io/CMakeLists.txt; CI sets it in the Release job). The exact-solver
# tests (Riemann, Sedov) are quick and unlabelled; the 1D and 2D gates run the resolution ladders (about
# three and four minutes on 16 OpenMP threads) against the built sphiros (build it first) and carry
# the label `validation`:
#   ctest -L validation     runs the gates;   ctest -LE validation   leaves them out.
if(SPHIROS_TEST_PYTHON)
  execute_process(COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${SPHIROS_TEST_PYTHONPATH}
                          ${SPHIROS_TEST_PYTHON} -c "import pytest, h5py, numpy"
                  RESULT_VARIABLE sphiros_pytest_missing OUTPUT_QUIET ERROR_QUIET)
endif()
if(SPHIROS_TEST_PYTHON AND NOT sphiros_pytest_missing)
  # pytest with the environment the suite needs; SPHIROS_VALIDATION_DIR, set per test, holds its cached runs.
  set(pytest_env ${CMAKE_COMMAND} -E env PYTHONPATH=${SPHIROS_TEST_PYTHONPATH} PYTHONDONTWRITEBYTECODE=1
                 SPHIROS_EXE=$<TARGET_FILE:sphiros>)
  set(pytest_cmd ${SPHIROS_TEST_PYTHON} -P -s -m pytest -q -p no:cacheprovider)
  set(pytest ${pytest_env} SPHIROS_VALIDATION_DIR=${CMAKE_CURRENT_BINARY_DIR}/runs_1d ${pytest_cmd})
  add_test(NAME validation_exact_riemann COMMAND ${pytest} test_riemann.py test_riemann_eos.py WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME validation_exact_sedov COMMAND ${pytest} test_sedov.py WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME validation_1d_gates COMMAND ${pytest} test_gates_1d.py WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(validation_1d_gates PROPERTIES LABELS validation TIMEOUT 3600)
  add_test(NAME validation_2d_gates
           COMMAND ${pytest_env} SPHIROS_VALIDATION_DIR=${CMAKE_CURRENT_BINARY_DIR}/runs_2d ${pytest_cmd} test_gates_2d.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(validation_2d_gates PROPERTIES LABELS validation TIMEOUT 7200)
  # Navier–Stokes (ticket 19): shear layer, Couette and Taylor–Green.
  add_test(NAME validation_viscous_gates
           COMMAND ${pytest_env} SPHIROS_VALIDATION_DIR=${CMAKE_CURRENT_BINARY_DIR}/runs_viscous ${pytest_cmd} test_gates_viscous.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(validation_viscous_gates PROPERTIES LABELS validation TIMEOUT 7200)
else()
  message(STATUS "SPHiros: Python validation suite skipped (SPHIROS_TEST_PYTHON needs pytest, numpy and h5py)")
endif()

# examples/sod.yaml and explosive_water.yaml on 2 and 4 ranks against 1 rank, to round-off (tickets 12, 18).
add_executable(sod_ranks sod_ranks.cpp)
target_link_libraries(sod_ranks PRIVATE sphiros_mpi_gtest_main SPHiros::driver)
target_compile_definitions(sod_ranks PRIVATE SPHIROS_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
foreach(n 2 4)
  add_test(NAME sod_ranks_${n} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${n} $<TARGET_FILE:sod_ranks>)
  set_tests_properties(sod_ranks_${n} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false" PROCESSORS ${n} TIMEOUT 300)
  # Validation case 05, JWL against Tait water (ticket 18): mixed EOS types across the rank boundaries.
  add_test(NAME explosive_water_ranks_${n} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${n} $<TARGET_FILE:sod_ranks>)
  set_tests_properties(explosive_water_ranks_${n} PROPERTIES
    ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false;SPHIROS_RANKS_INPUT=${PROJECT_SOURCE_DIR}/examples/explosive_water.yaml"
    PROCESSORS ${n} TIMEOUT 300)
endforeach()
