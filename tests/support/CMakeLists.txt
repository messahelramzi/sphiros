add_library(sphiros_kokkos_gtest_main STATIC kokkos_gtest_main.cpp)
target_link_libraries(sphiros_kokkos_gtest_main PUBLIC GTest::gtest Kokkos::kokkos)
