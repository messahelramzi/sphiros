add_library(sphiros_kokkos_gtest_main STATIC kokkos_gtest_main.cpp)
target_link_libraries(sphiros_kokkos_gtest_main PUBLIC GTest::gtest Kokkos::kokkos)

add_library(sphiros_mpi_gtest_main STATIC mpi_gtest_main.cpp)
target_link_libraries(sphiros_mpi_gtest_main PUBLIC GTest::gtest Kokkos::kokkos MPI::MPI_CXX)
