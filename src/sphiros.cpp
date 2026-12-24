/**
 * @file sphiros.cpp
 * @brief Main entry point for the SPHiros application.
 *
 * Initialises MPI and Kokkos and parses the command line. Input parsing and the start-up dispatch are
 * added by build ticket 05, the time loop by ticket 09.
 */
#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <CLI/CLI.hpp>

#include <string>

#include "particles/toolchain_checks.hpp"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int status = 0;
    {
        Kokkos::ScopeGuard kokkos(argc, argv);
        CLI::App app{"SPHiros"};
        std::string input_file;
        app.add_option("input", input_file, "Input YAML file")->required();
        try {
            app.parse(argc, argv);
        } catch (const CLI::ParseError& e) {
            status = app.exit(e);
        }
    }
    MPI_Finalize();
    return status;
}
