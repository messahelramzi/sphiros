add_executable(vtkhdf_reader vtkhdf_reader.cpp)
target_link_libraries(vtkhdf_reader PRIVATE sphiros_kokkos_gtest_main SPHIROS::io SPHIROS::input)
gtest_discover_tests(vtkhdf_reader)

add_executable(vtkhdf_writer vtkhdf_writer.cpp)
target_link_libraries(vtkhdf_writer PRIVATE sphiros_mpi_gtest_main SPHIROS::io)
gtest_discover_tests(vtkhdf_writer)
add_test(NAME vtkhdf_writer_2_ranks COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:vtkhdf_writer>)

# End to end (ticket 10 acceptance): sphiros runs small_tube.yaml and the examples, then h5py reads
# the output back.
# Needs a Python that imports h5py: set SPHIROS_TEST_PYTHON (and SPHIROS_TEST_PYTHONPATH if its
# packages live elsewhere); without one the check is skipped.
set(SPHIROS_TEST_PYTHON "" CACHE FILEPATH "Python with h5py and numpy for the output end-to-end test")
set(SPHIROS_TEST_PYTHONPATH "" CACHE STRING "PYTHONPATH for SPHIROS_TEST_PYTHON")
if(SPHIROS_TEST_PYTHON)
  execute_process(COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${SPHIROS_TEST_PYTHONPATH}
                          ${SPHIROS_TEST_PYTHON} -c "import h5py, numpy"
                  RESULT_VARIABLE sphiros_h5py_missing OUTPUT_QUIET ERROR_QUIET)
endif()
if(SPHIROS_TEST_PYTHON AND NOT sphiros_h5py_missing)
  set(run_dir ${CMAKE_CURRENT_BINARY_DIR}/end_to_end)
  math(EXPR ranks_4_cores "4 * ${SPHIROS_TEST_THREADS}")  # 4 ranks of SPHIROS_TEST_THREADS threads
  file(MAKE_DIRECTORY ${run_dir})
  add_test(NAME output_end_to_end_run COMMAND ${CMAKE_COMMAND} -E env OMP_PROC_BIND=false OMP_NUM_THREADS=${SPHIROS_TEST_THREADS}
           $<TARGET_FILE:sphiros> ${CMAKE_CURRENT_SOURCE_DIR}/end_to_end/small_tube.yaml
           WORKING_DIRECTORY ${run_dir})
  set_tests_properties(output_end_to_end_run PROPERTIES FIXTURES_SETUP small_tube_output PROCESSORS ${SPHIROS_TEST_THREADS})
  add_test(NAME output_end_to_end_h5py COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${SPHIROS_TEST_PYTHONPATH}
           ${SPHIROS_TEST_PYTHON} -P -s ${CMAKE_CURRENT_SOURCE_DIR}/end_to_end/read_output.py ${run_dir}/small_tube_out)
  set_tests_properties(output_end_to_end_h5py PROPERTIES FIXTURES_REQUIRED small_tube_output)
  add_test(NAME sod_example_run COMMAND ${CMAKE_COMMAND} -E env OMP_PROC_BIND=false OMP_NUM_THREADS=${SPHIROS_TEST_THREADS}
           $<TARGET_FILE:sphiros> ${PROJECT_SOURCE_DIR}/examples/sod.yaml WORKING_DIRECTORY ${run_dir})
  set_tests_properties(sod_example_run PROPERTIES FIXTURES_SETUP sod_output PROCESSORS ${SPHIROS_TEST_THREADS})
  add_test(NAME sod_example_h5py COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${SPHIROS_TEST_PYTHONPATH}
           ${SPHIROS_TEST_PYTHON} -P -s ${CMAKE_CURRENT_SOURCE_DIR}/end_to_end/check_sod_output.py ${run_dir}/out)
  set_tests_properties(sod_example_h5py PROPERTIES FIXTURES_REQUIRED sod_output)
  # The output fields temperature and void_fraction of the water EOS (ticket 20).
  add_test(NAME water_thermo_run COMMAND ${CMAKE_COMMAND} -E env OMP_PROC_BIND=false OMP_NUM_THREADS=${SPHIROS_TEST_THREADS}
           $<TARGET_FILE:sphiros> ${CMAKE_CURRENT_SOURCE_DIR}/end_to_end/water_thermo.yaml
           WORKING_DIRECTORY ${run_dir})
  set_tests_properties(water_thermo_run PROPERTIES FIXTURES_SETUP water_thermo_output PROCESSORS ${SPHIROS_TEST_THREADS})
  add_test(NAME water_thermo_h5py COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${SPHIROS_TEST_PYTHONPATH}
           ${SPHIROS_TEST_PYTHON} -P -s ${CMAKE_CURRENT_SOURCE_DIR}/end_to_end/check_water_thermo.py ${run_dir}/water_thermo_out)
  set_tests_properties(water_thermo_h5py PROPERTIES FIXTURES_REQUIRED water_thermo_output)
  # The same example on 4 ranks (ticket 12): one VTKHDF piece per rank, the same checks.
  file(MAKE_DIRECTORY ${run_dir}/ranks_4)
  add_test(NAME sod_example_4_ranks_run COMMAND ${CMAKE_COMMAND} -E env OMP_PROC_BIND=false OMP_NUM_THREADS=${SPHIROS_TEST_THREADS}
           ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:sphiros> ${PROJECT_SOURCE_DIR}/examples/sod.yaml
           WORKING_DIRECTORY ${run_dir}/ranks_4)
  set_tests_properties(sod_example_4_ranks_run PROPERTIES FIXTURES_SETUP sod_output_4_ranks PROCESSORS ${ranks_4_cores})
  add_test(NAME sod_example_4_ranks_h5py COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${SPHIROS_TEST_PYTHONPATH}
           ${SPHIROS_TEST_PYTHON} -P -s ${CMAKE_CURRENT_SOURCE_DIR}/end_to_end/check_sod_output.py ${run_dir}/ranks_4/out 4)
  set_tests_properties(sod_example_4_ranks_h5py PROPERTIES FIXTURES_REQUIRED sod_output_4_ranks)
  # examples/sedov_2d.yaml on 4 ranks: snapshots, energy conservation and the shock radius.
  file(MAKE_DIRECTORY ${run_dir}/sedov_2d)
  add_test(NAME sedov_2d_example_run COMMAND ${CMAKE_COMMAND} -E env OMP_PROC_BIND=false OMP_NUM_THREADS=${SPHIROS_TEST_THREADS}
           ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:sphiros> ${PROJECT_SOURCE_DIR}/examples/sedov_2d.yaml
           WORKING_DIRECTORY ${run_dir}/sedov_2d)
  set_tests_properties(sedov_2d_example_run PROPERTIES FIXTURES_SETUP sedov_2d_output PROCESSORS ${ranks_4_cores} TIMEOUT 600
                       LABELS slow)
  add_test(NAME sedov_2d_example_h5py COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${SPHIROS_TEST_PYTHONPATH}
           ${SPHIROS_TEST_PYTHON} -P -s ${CMAKE_CURRENT_SOURCE_DIR}/end_to_end/check_sedov_output.py ${run_dir}/sedov_2d/out 4)
  set_tests_properties(sedov_2d_example_h5py PROPERTIES FIXTURES_REQUIRED sedov_2d_output LABELS slow)
  # The example with the other two discretisations on 4 ranks (ticket 17): the same checks.
  file(READ ${PROJECT_SOURCE_DIR}/examples/sod.yaml sod_text)
  foreach(disc mass volume)
    string(REPLACE "discretisation:  number_density" "discretisation:  ${disc}" disc_text "${sod_text}")
    if(disc_text STREQUAL sod_text)
      message(FATAL_ERROR "examples/sod.yaml: no 'discretisation:  number_density' to replace")
    endif()
    file(MAKE_DIRECTORY ${run_dir}/${disc}_4)
    file(WRITE ${run_dir}/${disc}_4/sod_${disc}.yaml "${disc_text}")
    add_test(NAME sod_example_${disc}_4_ranks_run COMMAND ${CMAKE_COMMAND} -E env OMP_PROC_BIND=false OMP_NUM_THREADS=${SPHIROS_TEST_THREADS}
             ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:sphiros> sod_${disc}.yaml
             WORKING_DIRECTORY ${run_dir}/${disc}_4)
    set_tests_properties(sod_example_${disc}_4_ranks_run PROPERTIES FIXTURES_SETUP sod_output_${disc} PROCESSORS ${ranks_4_cores})
    add_test(NAME sod_example_${disc}_4_ranks_h5py COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${SPHIROS_TEST_PYTHONPATH}
             ${SPHIROS_TEST_PYTHON} -P -s ${CMAKE_CURRENT_SOURCE_DIR}/end_to_end/check_sod_output.py ${run_dir}/${disc}_4/out 4)
    set_tests_properties(sod_example_${disc}_4_ranks_h5py PROPERTIES FIXTURES_REQUIRED sod_output_${disc})
  endforeach()
else()
  message(STATUS "SPHIROS: output end-to-end test skipped (set SPHIROS_TEST_PYTHON to a Python with h5py)")
endif()

# Restart end to end (tickets 13 and 15): stopped and restarted runs against an uninterrupted one, on the
# same and on other rank counts; bit for bit in 1D, and in 2D and 3D on the same rank count, to round-off
# otherwise (check_restart.py). The 1D tests keep their names: restart_end_to_end_<before>_to_<after>_ranks.
if(SPHIROS_TEST_PYTHON AND NOT sphiros_h5py_missing)
  string(REPLACE ";" " " restart_preflags "${MPIEXEC_PREFLAGS}")  # one environment variable, space separated
  foreach(case ";restart_tube.yaml" "2d_;restart_sod_2d.yaml" "3d_;restart_sod_3d.yaml")
    list(GET case 0 tag)
    list(GET case 1 input)
    foreach(pair "1;1" "2;2" "2;1" "2;4")
      list(GET pair 0 before)
      list(GET pair 1 after)
      set(name restart_end_to_end_${tag}${before}_to_${after}_ranks)
      add_test(NAME ${name}
               COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${SPHIROS_TEST_PYTHONPATH}
                       "SPHIROS_MPIEXEC_PREFLAGS=${restart_preflags}" SPHIROS_TEST_THREADS=${SPHIROS_TEST_THREADS}
                       ${SPHIROS_TEST_PYTHON} -P -s ${CMAKE_CURRENT_SOURCE_DIR}/end_to_end/check_restart.py
                       $<TARGET_FILE:sphiros> ${MPIEXEC_EXECUTABLE} ${before} ${after}
                       ${CMAKE_CURRENT_BINARY_DIR}/restart_${tag}${before}_${after} ${input})
      math(EXPR restart_cores "4 * ${SPHIROS_TEST_THREADS}")
      set_tests_properties(${name} PROPERTIES PROCESSORS ${restart_cores} TIMEOUT 900)
      if(tag STREQUAL "3d_")
        set_tests_properties(${name} PROPERTIES LABELS slow)  # minutes each in a coverage build
      endif()
    endforeach()
  endforeach()
endif()
