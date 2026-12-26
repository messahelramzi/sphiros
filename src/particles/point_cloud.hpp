/// \file
/// Host arrays of Particles as a file holds them (ADR 0010): `io` reads a VTKHDF file into a PointCloud,
/// and `input` turns it into Particles. Plain data, so neither module depends on the other.
#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace sphiros {

/// Particles on the host as a VTKHDF file holds them: coordinates and named point-data arrays, in file
/// order. What io's reader returns.
struct PointCloud {
    /// One point-data array: `components` values per point, point-major.
    struct Array {
        int components = 1;          ///< values per point
        std::vector<double> values;  ///< size() × components values
    };

    /// Coordinates, 3 per point (VTK pads lower dimensions with zeros).
    std::vector<double> points;
    std::map<std::string, Array> point_data;  ///< the point-data arrays, by name
    /// The file's FieldData arrays (time, step, a checkpoint's clock), each flattened.
    std::map<std::string, std::vector<double>> field_data;

    std::size_t size() const { return points.size() / 3; }  ///< the number of points
};

}  // namespace sphiros
