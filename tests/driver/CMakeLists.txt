add_executable(startup startup.cpp)
target_link_libraries(startup PRIVATE sphiros_kokkos_gtest_main SPHIROS::driver)
gtest_discover_tests(startup)

add_executable(solver_config solver_config.cpp)
target_link_libraries(solver_config PRIVATE sphiros_kokkos_gtest_main SPHIROS::driver)
target_compile_definitions(solver_config PRIVATE SPHIROS_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
gtest_discover_tests(solver_config)

add_executable(time_loop time_loop.cpp)
target_link_libraries(time_loop PRIVATE sphiros_mpi_gtest_main SPHIROS::driver)
gtest_discover_tests(time_loop)

add_executable(output_observer output_observer.cpp)
target_link_libraries(output_observer PRIVATE sphiros_mpi_gtest_main SPHIROS::driver)
gtest_discover_tests(output_observer)
add_test(NAME output_observer_2_ranks COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:output_observer>)

# The one-time partition on 1 to 4 ranks (ticket 12).
add_executable(decomposition decomposition.cpp)
target_link_libraries(decomposition PRIVATE sphiros_mpi_gtest_main SPHIROS::driver)
foreach(n 1 2 3 4)
  add_test(NAME decomposition_${n}_ranks COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${n} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:decomposition>)
  set_tests_properties(decomposition_${n}_ranks PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false" PROCESSORS ${n} TIMEOUT 300)
endforeach()

# Checkpoints (ticket 13): the round trip, any rank count reading its blocks, the observer.
add_executable(checkpoint checkpoint.cpp)
target_link_libraries(checkpoint PRIVATE sphiros_mpi_gtest_main SPHIROS::driver)
foreach(n 1 2)
  add_test(NAME checkpoint_${n}_ranks COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${n} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:checkpoint>)
  set_tests_properties(checkpoint_${n}_ranks PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false" PROCESSORS ${n} TIMEOUT 300)
endforeach()
