add_executable(symmetric_search symmetric_search.cpp)
target_link_libraries(symmetric_search PRIVATE sphiros_kokkos_gtest_main SPHIROS::neighbour_search)
gtest_discover_tests(symmetric_search)

# The MPI halo on 1, 2 and 4 ranks (ticket 12): ghost and pair sets against a gathered brute force.
add_executable(mpi_halo mpi_halo.cpp)
target_link_libraries(mpi_halo PRIVATE sphiros_mpi_gtest_main SPHIROS::ghosts SPHIROS::neighbour_search)
foreach(n 1 2 4)
  add_test(NAME mpi_halo_${n}_ranks COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${n} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mpi_halo>)
  set_tests_properties(mpi_halo_${n}_ranks PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false" PROCESSORS ${n} TIMEOUT 300)
endforeach()
