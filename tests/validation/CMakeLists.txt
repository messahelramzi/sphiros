add_executable(sod_fortran sod_fortran.cpp)
target_link_libraries(sod_fortran PRIVATE sphiros_mpi_gtest_main SPHiros::driver)
target_compile_definitions(sod_fortran PRIVATE SPHIROS_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
gtest_discover_tests(sod_fortran)
