/// \file
/// Reads the Particles of a VTKHDF UnstructuredGrid file (ADR 0010): initial-Particle files and
/// checkpoints (build ticket 13). VTKHDF stores the pieces one after another in each dataset, so the
/// reader ignores piece boundaries: it reads the global point range in file order, or a contiguous block
/// of it (a rank's share of a checkpoint). Cells are not read.
#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>

#include "particles/point_cloud.hpp"

namespace sphiros::io {

/// A file that cannot be read as VTKHDF; the message starts with the path.
class FileError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

/// A block of points, [first, first + count) in file order.
struct RowRange {
    std::size_t first = 0;  ///< the first point's index in the file
    std::size_t count = 0;  ///< the number of points
};

/// The number of points of a VTKHDF UnstructuredGrid file: the sum of NumberOfPoints over the pieces.
std::size_t countVTKHDFPoints(const std::string& path);

/// Points, every point-data array and every FieldData array of a VTKHDF UnstructuredGrid file, converted
/// to double: all the points, or the block `rows`. Two-phase: the point count is read and checked first
/// (a block must lie inside it), then the data.
PointCloud readVTKHDF(const std::string& path, std::optional<RowRange> rows = std::nullopt);

}  // namespace sphiros::io
