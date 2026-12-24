/**
 * @file sphiros.cpp
 * @brief Main entry point for the SPHiros application.
 *
 * This file initializes the MPI and Kokkos runtimes, parses command-line
 * arguments and reads the input mesh. Replaced by the driver in build ticket 09.
 */

// std includes
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
// mpi includes
#include <mpi.h>
// kokkos includes
#include <Kokkos_Core.hpp>

#include "particles/toolchain_checks.hpp"
// yaml-cpp includes
#include <yaml-cpp/yaml.h>
// CLI includes
#include <CLI/CLI.hpp>
// io includes (test-only)
#include "io/pymeshio_wrapper.hpp"

/**
 * @brief Main function for the SPHiros application.
 *
 * Initializes MPI and Kokkos runtimes, parses command-line arguments and reads the mesh.
 *
 * @param argc Number of command-line arguments.
 * @param argv Array of command-line arguments.
 * @return int Exit code of the application.
 */
int main(int argc, char** argv) {
    // Initialize the MPI runtime
    MPI_Init(&argc, &argv);
    // Initialize the Kokkos runtime
    Kokkos::initialize(argc, argv);

    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    CLI::App app{"SPHiros Command-Line Parser"};
    std::string input_file;
    app.add_option("-i,--input", input_file, "Input YAML file")->required();
    std::string output_file;
    app.add_option("-o,--output", output_file, "Output file");
    bool verbose = false;
    app.add_flag("-v,--verbose", verbose, "Enable verbose output");

    // Parse command-line arguments
    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError& e) {
        // Finalize the Kokkos runtime
        Kokkos::finalize();
        MPI_Finalize();
        return app.exit(e);
    }

    if (world_rank == 0) {
        // Display parsed values
        std::cout << "Input File: " << input_file << std::endl;
        std::cout << "Output File: " << output_file << std::endl;
        std::cout << "Verbose: " << (verbose ? "Enabled" : "Disabled")
                  << std::endl;
    }

    // Read the mesh using meshio (if specified)
    std::filesystem::path yaml_path(input_file);
    std::string yaml_folder = yaml_path.parent_path().string();

    YAML::Node config = YAML::LoadFile(input_file);

    std::string mesh_file = yaml_folder + "/";
    if (config["mesh"]) {
        auto mesh_prefix = config["mesh"].as<std::string>();
        mesh_file += mesh_prefix + "/" + mesh_prefix + "_" +
                     std::to_string(world_rank) + ".vtu";
    } else {
        if (world_rank == 0) {
            std::cerr << "Error: 'mesh' section not found in the YAML file."
                      << std::endl;
        }
    }

    auto res_file = "results_" + std::to_string(world_rank) + ".vtu";

    if (world_rank == 0) {
        std::cout << "Mesh File: " << mesh_file << std::endl;
        std::cout << "Output File: " << res_file << std::endl;
    }
    // use_meshio(mesh_file, "results_" + std::to_string(world_rank) + ".vtu");
    try {
        std::cout << "Ramzi0" << std::endl;
        pybind11::scoped_interpreter guard{};  // Start the Python interpreter

        // Import the meshio library
        std::cout << "Ramzi1" << std::endl;
        pybind11::module meshio = pybind11::module::import("meshio");

        // Read the mesh file
        std::cout << "Ramzi2" << std::endl;
        pybind11::object mesh = meshio.attr("read")(mesh_file);

        // Write the mesh to a new file
        std::cout << "Ramzi3" << std::endl;
        meshio.attr("write")(res_file, mesh);

        std::cout << "Ramzi4" << std::endl;
        std::cout << "Mesh successfully read from " << input_file
                  << " and written to " << res_file << std::endl;
    } catch (const pybind11::error_already_set& e) {
        std::cerr << "Python error: " << e.what() << std::endl;
    }

    // Finalize the Kokkos runtime
    Kokkos::finalize();
    // Finalize the MPI runtime
    MPI_Finalize();

    return 0;
}