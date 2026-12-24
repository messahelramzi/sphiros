// GoogleTest main that holds MPI and the Kokkos runtime for the whole test binary.
#include <mpi.h>

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int result = 0;
    {
        Kokkos::ScopeGuard kokkos(argc, argv);
        ::testing::InitGoogleTest(&argc, argv);
        result = RUN_ALL_TESTS();
    }
    MPI_Finalize();
    return result;
}
