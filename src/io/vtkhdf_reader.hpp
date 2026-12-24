// Reads the Particles of a VTKHDF UnstructuredGrid file (ADR 0010): initial-Particle files now, and the
// checkpoint reader of build ticket 13. Every piece is read: VTKHDF stores the pieces one after another
// in each dataset, so the result is the global point range in file order. Cells are not read.
#pragma once

#include <stdexcept>
#include <string>

#include "particles/point_cloud.hpp"

namespace sphiros::io {

/// A file that cannot be read as VTKHDF; the message starts with the path.
class FileError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

/// Points and every point-data array of a VTKHDF UnstructuredGrid file, converted to double. Two-phase:
/// the point count (the sum of NumberOfPoints over the pieces) is read and checked first, then the data.
PointCloud readVTKHDF(const std::string& path);

}  // namespace sphiros::io
