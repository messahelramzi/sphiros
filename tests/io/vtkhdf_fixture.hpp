// Test-only VTKHDF writer (serial HDF5 C API): a valid UnstructuredGrid of vertex cells, one piece per
// PointCloud, written the way VTK and ParaView lay it out. The production writer is PDI.
#pragma once

#include <hdf5.h>

#include <cstdint>
#include <string>
#include <vector>

#include "particles/point_cloud.hpp"

namespace sphiros::test {

struct FixtureOptions {
    std::string type          = "UnstructuredGrid";
    bool variable_length_type = true;   // h5py writes variable-length strings, VTK fixed-length
    bool steps                = false;  // add a Steps group, as in a time-series file
};

namespace detail {
inline void writeDataset(hid_t group, const char* name, hid_t mem_type, hid_t file_type, const void* data,
                         std::vector<hsize_t> dims) {
    const hid_t space = H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr);
    const hid_t set   = H5Dcreate2(group, name, file_type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dims[0] > 0) H5Dwrite(set, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
    H5Dclose(set);
    H5Sclose(space);
}
}  // namespace detail

/// Writes `pieces` (each with the same point-data arrays) to `path`. Arrays named in `int_arrays` are
/// stored as int32, the others as float64; Points are stored as float32 when `float_points`.
inline void writeVTKHDF(const std::string& path, const std::vector<PointCloud>& pieces, const FixtureOptions& opt = {},
                        const std::vector<std::string>& int_arrays = {}, bool float_points = false) {
    const hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    const hid_t root = H5Gcreate2(file, "VTKHDF", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

    const std::int64_t version[2] = {2, 1};
    hsize_t two                   = 2;
    hid_t space                   = H5Screate_simple(1, &two, nullptr);
    hid_t attr                    = H5Acreate2(root, "Version", H5T_STD_I64LE, space, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(attr, H5T_NATIVE_INT64, version);
    H5Aclose(attr);
    H5Sclose(space);

    const hid_t str = H5Tcopy(H5T_C_S1);
    space           = H5Screate(H5S_SCALAR);
    if (opt.variable_length_type) {
        H5Tset_size(str, H5T_VARIABLE);
        const char* value = opt.type.c_str();
        attr              = H5Acreate2(root, "Type", str, space, H5P_DEFAULT, H5P_DEFAULT);
        H5Awrite(attr, str, &value);
    } else {
        H5Tset_size(str, opt.type.size());
        attr = H5Acreate2(root, "Type", str, space, H5P_DEFAULT, H5P_DEFAULT);
        H5Awrite(attr, str, opt.type.c_str());
    }
    H5Aclose(attr);
    H5Sclose(space);
    H5Tclose(str);

    std::vector<std::int64_t> n_points, n_cells, n_conn, connectivity, offsets;
    std::vector<std::uint8_t> types;
    std::vector<double> points;
    for (const auto& p : pieces) {
        const auto n = static_cast<std::int64_t>(p.size());
        n_points.push_back(n);
        n_cells.push_back(n);
        n_conn.push_back(n);
        for (std::int64_t i = 0; i < n; ++i) connectivity.push_back(i);  // local to the piece
        for (std::int64_t i = 0; i <= n; ++i) offsets.push_back(i);
        types.insert(types.end(), static_cast<std::size_t>(n), std::uint8_t{1});  // VTK_VERTEX
        points.insert(points.end(), p.points.begin(), p.points.end());
    }
    const auto np = static_cast<hsize_t>(pieces.size());
    detail::writeDataset(root, "NumberOfPoints", H5T_NATIVE_INT64, H5T_STD_I64LE, n_points.data(), {np});
    detail::writeDataset(root, "NumberOfCells", H5T_NATIVE_INT64, H5T_STD_I64LE, n_cells.data(), {np});
    detail::writeDataset(root, "NumberOfConnectivityIds", H5T_NATIVE_INT64, H5T_STD_I64LE, n_conn.data(), {np});
    detail::writeDataset(root, "Connectivity", H5T_NATIVE_INT64, H5T_STD_I64LE, connectivity.data(),
                         {connectivity.size()});
    detail::writeDataset(root, "Offsets", H5T_NATIVE_INT64, H5T_STD_I64LE, offsets.data(), {offsets.size()});
    detail::writeDataset(root, "Types", H5T_NATIVE_UINT8, H5T_STD_U8LE, types.data(), {types.size()});
    detail::writeDataset(root, "Points", H5T_NATIVE_DOUBLE, float_points ? H5T_IEEE_F32LE : H5T_IEEE_F64LE,
                         points.data(), {points.size() / 3, 3});

    const hid_t data = H5Gcreate2(root, "PointData", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (!pieces.empty()) {
        for (const auto& [name, first] : pieces[0].point_data) {
            std::vector<double> values;
            for (const auto& p : pieces) {
                const auto& a = p.point_data.at(name);
                values.insert(values.end(), a.values.begin(), a.values.end());
            }
            const auto c       = static_cast<hsize_t>(first.components);
            const hsize_t rows = values.size() / c;
            bool as_int        = false;
            for (const auto& i : int_arrays) as_int |= i == name;
            std::vector<hsize_t> dims = c == 1 ? std::vector<hsize_t>{rows} : std::vector<hsize_t>{rows, c};
            if (as_int) {
                std::vector<std::int32_t> ints(values.begin(), values.end());
                detail::writeDataset(data, name.c_str(), H5T_NATIVE_INT32, H5T_STD_I32LE, ints.data(), dims);
            } else {
                detail::writeDataset(data, name.c_str(), H5T_NATIVE_DOUBLE, H5T_IEEE_F64LE, values.data(), dims);
            }
        }
    }
    H5Gclose(data);
    if (opt.steps) H5Gclose(H5Gcreate2(root, "Steps", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    H5Gclose(root);
    H5Fclose(file);
}

}  // namespace sphiros::test
