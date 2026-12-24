add_executable(startup startup.cpp)
target_link_libraries(startup PRIVATE sphiros_kokkos_gtest_main SPHiros::driver)
gtest_discover_tests(startup)

add_executable(solver_config solver_config.cpp)
target_link_libraries(solver_config PRIVATE sphiros_kokkos_gtest_main SPHiros::driver)
target_compile_definitions(solver_config PRIVATE SPHIROS_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
gtest_discover_tests(solver_config)

add_executable(time_loop time_loop.cpp)
target_link_libraries(time_loop PRIVATE sphiros_mpi_gtest_main SPHiros::driver)
gtest_discover_tests(time_loop)

add_executable(output_observer output_observer.cpp)
target_link_libraries(output_observer PRIVATE sphiros_mpi_gtest_main SPHiros::driver)
gtest_discover_tests(output_observer)
add_test(NAME output_observer_2_ranks COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 $<TARGET_FILE:output_observer>)
