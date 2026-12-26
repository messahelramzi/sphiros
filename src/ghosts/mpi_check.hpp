/// \file
/// MPI return-code checks for the MPI halo and the one-time partition.
#pragma once

#include <mpi.h>

#include <stdexcept>
#include <string>

namespace sphiros::detail {

/// Throws std::runtime_error "<where>: <what> failed" unless code is MPI_SUCCESS.
inline void checkMPI(int code, const char* where, const char* what) {
    if (code != MPI_SUCCESS) throw std::runtime_error(std::string(where) + ": " + what + " failed");
}

}  // namespace sphiros::detail
