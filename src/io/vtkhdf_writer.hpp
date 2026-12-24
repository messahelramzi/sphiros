// VTKHDF UnstructuredGrid output (spec §11, ADR 0007): one file per output step, one VTK_VERTEX cell per
// Particle, one piece per rank (empty pieces allowed).
//
//  1. Rank 0 writes the skeleton with the HDF5 C API: the VTKHDF group, its Type/Version string
//     attributes (PDI 1.13 cannot write strings), the `units` label, the per-piece counts and the
//     TimeValue / Step field data. These are a few numbers per rank, gathered to rank 0.
//  2. PDI decl_hdf5 writes every per-point dataset in parallel into that file: Points, Connectivity,
//     Offsets, Types and the point data, each rank at the offsets computed here (MPI_Exscan).
//
// The staging to host (persistent mirrors, LayoutLeft → row-major, vectors padded to 3, symmetric
// tensors to 6 and full tensors to 9) is in vtkhdf_staging.hpp; this interface takes host arrays.
#pragma once

#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "particles/field_descriptors.hpp"

namespace sphiros::io {

/// PDI for the process: initialised with io's configuration, finalised on destruction. Create one
/// after MPI_Init and before any write; destroy it before MPI_Finalize. Only one may exist at a time.
class PdiSession {
   public:
    PdiSession();
    ~PdiSession();
    PdiSession(const PdiSession&)            = delete;
    PdiSession& operator=(const PdiSession&) = delete;
};

/// One point-data array of this rank's piece: n rows of `components` doubles, row-major. `components`
/// is 1, 3, 6 or 9, matching the field's kind (scalar, vector, symmetric tensor, full tensor).
struct PointArray {
    std::string name;
    int components = 1;
    const double* values = nullptr;
};

/// This rank's piece: n Particles, their positions padded to 3 components, global ids, part ids and the
/// selected point-data arrays (the same names, in the same order, on every rank).
struct Piece {
    std::size_t n = 0;
    const double* points            = nullptr;  ///< n × 3
    const std::int64_t* global_id   = nullptr;
    const std::int32_t* part_id     = nullptr;
    std::vector<PointArray> arrays;
};

/// The point-data components VTKHDF stores for a real field of the given kind, after padding (spec §11):
/// a vector 3, a symmetric tensor 6, the full tensor 9, a scalar 1.
constexpr int paddedComponents(FieldKind kind) {
    return kind == FieldKind::Vector ? 3 : kind == FieldKind::SymTensor ? 6 : kind == FieldKind::Tensor ? 9 : 1;
}

/// What the file records about the step.
struct StepInfo {
    double time       = 0;
    std::int64_t step = 0;
    std::string units;
};

/// Writes one VTKHDF file at `path`, replacing it. Collective over `comm`.
void writeVTKHDF(const std::string& path, const Piece& piece, const StepInfo& info, MPI_Comm comm);

}  // namespace sphiros::io
