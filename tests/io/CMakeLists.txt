add_executable(vtkhdf_reader vtkhdf_reader.cpp)
target_link_libraries(vtkhdf_reader PRIVATE sphiros_kokkos_gtest_main SPHiros::io SPHiros::input)
gtest_discover_tests(vtkhdf_reader)
