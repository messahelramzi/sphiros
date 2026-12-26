/// \file
/// The directory of an output or checkpoint prefix (spec §10, §11), created by rank 0 at start-up.
#pragma once

#include <mpi.h>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

namespace sphiros::detail {

/// Rank 0 creates the parent directory of `prefix` (if it has one); every rank throws if it could not.
/// Collective over `comm`. `section` names the input section in the error.
inline void createPrefixDirectory(const std::string& prefix, const std::string& section, MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const std::filesystem::path dir = std::filesystem::path(prefix).parent_path();
    int failed                      = 0;
    if (rank == 0 && !dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        failed = ec ? 1 : 0;
    }
    MPI_Bcast(&failed, 1, MPI_INT, 0, comm);
    if (failed) throw std::runtime_error(section + ": cannot create the directory " + dir.string());
}

}  // namespace sphiros::detail
