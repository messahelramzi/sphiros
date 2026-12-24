add_executable(rates rates.cpp)
target_link_libraries(rates PRIVATE sphiros_kokkos_gtest_main SPHiros::spatial_solvers)
gtest_discover_tests(rates)
