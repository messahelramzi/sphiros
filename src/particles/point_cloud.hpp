// Host arrays of Particles as a file holds them (ADR 0010): `io` reads a VTKHDF file into a PointCloud,
// and `input` turns it into Particles. Plain data, so neither module depends on the other.
#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace sphiros {

struct PointCloud {
    /// One point-data array: `components` values per point, point-major.
    struct Array {
        int components = 1;
        std::vector<double> values;
    };

    /// Coordinates, 3 per point (VTK pads lower dimensions with zeros).
    std::vector<double> points;
    std::map<std::string, Array> point_data;
    /// The file's FieldData arrays (time, step, a checkpoint's clock), each flattened.
    std::map<std::string, std::vector<double>> field_data;

    std::size_t size() const { return points.size() / 3; }
};

}  // namespace sphiros
