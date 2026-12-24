add_executable(startup startup.cpp)
target_link_libraries(startup PRIVATE sphiros_kokkos_gtest_main SPHiros::driver)
gtest_discover_tests(startup)
