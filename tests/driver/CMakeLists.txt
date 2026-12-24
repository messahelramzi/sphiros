add_executable(startup startup.cpp)
target_link_libraries(startup PRIVATE sphiros_kokkos_gtest_main SPHiros::driver)
gtest_discover_tests(startup)

add_executable(solver_config solver_config.cpp)
target_link_libraries(solver_config PRIVATE sphiros_kokkos_gtest_main SPHiros::driver)
target_compile_definitions(solver_config PRIVATE SPHIROS_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
gtest_discover_tests(solver_config)
