// VTKHDF reading through the HDF5 C API (ADR 0010). Serial: the rank that creates the initial Particles
// reads the whole file; the one-time partition distributes them (ADR 0009).
#include "io/vtkhdf_reader.hpp"

#include <hdf5.h>

#include <cstdint>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace sphiros::io {
namespace {

/// Closes an HDF5 identifier on scope exit.
class Handle {
   public:
    Handle(hid_t id, herr_t (*close)(hid_t)) : id_(id), close_(close) {}
    Handle(const Handle&)            = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() {
        if (id_ >= 0) close_(id_);
    }
    hid_t get() const { return id_; }
    bool valid() const { return id_ >= 0; }

   private:
    hid_t id_;
    herr_t (*close_)(hid_t);
};

/// Silences HDF5's automatic error printing while a reader runs; the reader reports errors itself.
class QuietErrors {
   public:
    QuietErrors() {
        H5Eget_auto2(H5E_DEFAULT, &func_, &data_);
        H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    }
    QuietErrors(const QuietErrors&)            = delete;
    QuietErrors& operator=(const QuietErrors&) = delete;
    ~QuietErrors() { H5Eset_auto2(H5E_DEFAULT, func_, data_); }

   private:
    H5E_auto2_t func_ = nullptr;
    void* data_       = nullptr;
};

class Reader {
   public:
    explicit Reader(std::string path) : path_(std::move(path)) {}

    PointCloud read() {
        const Handle file(H5Fopen(path_.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
        if (!file.valid()) fail("cannot open as HDF5");
        const Handle root(H5Gopen2(file.get(), "VTKHDF", H5P_DEFAULT), H5Gclose);
        if (!root.valid()) fail("no VTKHDF group");
        const std::string type = stringAttribute(root.get(), "Type");
        if (type != "UnstructuredGrid") fail("VTKHDF Type is '" + type + "', expected 'UnstructuredGrid'");
        if (H5Lexists(root.get(), "Steps", H5P_DEFAULT) > 0)
            fail("a time series (VTKHDF Steps group); give a single-step file");

        // Phase 1: the global point count.
        std::size_t pieces = 0, count_cols = 0;
        const std::vector<double> per_piece = readDataset(root.get(), "NumberOfPoints", pieces, count_cols);
        if (count_cols != 1) fail("NumberOfPoints is not one-dimensional");
        std::size_t n = 0;
        for (const double c : per_piece) {
            if (!(c >= 0) || c != std::floor(c)) fail("NumberOfPoints holds " + std::to_string(c) + ", not a count");
            n += static_cast<std::size_t>(c);
        }

        // Phase 2: the data.
        PointCloud cloud;
        std::size_t rows = 0, cols = 0;
        cloud.points = readDataset(root.get(), "Points", rows, cols);
        if (rows != n || cols != 3)
            fail("Points has shape " + std::to_string(rows) + " x " + std::to_string(cols) + ", expected " +
                 std::to_string(n) + " x 3");

        const Handle data(H5Gopen2(root.get(), "PointData", H5P_DEFAULT), H5Gclose);
        if (!data.valid()) return cloud;
        H5G_info_t info{};
        if (H5Gget_info(data.get(), &info) < 0) fail("cannot list PointData");
        for (hsize_t k = 0; k < info.nlinks; ++k) {
            const std::string name = linkName(data.get(), k);
            PointCloud::Array array;
            std::size_t array_rows = 0, components = 0;
            array.values = readDataset(data.get(), name, array_rows, components);
            if (array_rows != n)
                fail("PointData/" + name + " has " + std::to_string(array_rows) + " values, expected " + std::to_string(n));
            array.components       = static_cast<int>(components);
            cloud.point_data[name] = std::move(array);
        }
        return cloud;
    }

   private:
    std::string path_;
    QuietErrors quiet_;

    [[noreturn]] void fail(const std::string& what) const { throw FileError(path_ + ": " + what); }

    /// A one- or two-dimensional dataset as doubles, with its shape (rows, cols); cols is 1 for 1-D.
    std::vector<double> readDataset(hid_t group, const std::string& name, std::size_t& rows, std::size_t& cols) const {
        const Handle set(H5Dopen2(group, name.c_str(), H5P_DEFAULT), H5Dclose);
        if (!set.valid()) fail("no dataset " + name);
        const Handle space(H5Dget_space(set.get()), H5Sclose);
        if (!space.valid()) fail("cannot read the shape of " + name);
        const int rank = H5Sget_simple_extent_ndims(space.get());
        if (rank < 1 || rank > 2) fail(name + " has rank " + std::to_string(rank) + ", expected 1 or 2");
        hsize_t dims[2] = {0, 1};
        H5Sget_simple_extent_dims(space.get(), dims, nullptr);
        rows = static_cast<std::size_t>(dims[0]);
        cols = rank == 2 ? static_cast<std::size_t>(dims[1]) : 1;
        std::vector<double> values(rows * cols);
        if (!values.empty() && H5Dread(set.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) < 0)
            fail("cannot read " + name + " as numbers");
        return values;
    }

    /// A string attribute, fixed-length or variable-length.
    std::string stringAttribute(hid_t object, const char* name) const {
        const Handle attr(H5Aopen(object, name, H5P_DEFAULT), H5Aclose);
        if (!attr.valid()) fail(std::string("no VTKHDF attribute ") + name);
        const Handle type(H5Aget_type(attr.get()), H5Tclose);
        const Handle space(H5Aget_space(attr.get()), H5Sclose);
        if (!type.valid() || !space.valid() || H5Sget_simple_extent_npoints(space.get()) != 1)
            fail(std::string("VTKHDF attribute ") + name + " is not a single string");
        if (H5Tget_class(type.get()) != H5T_STRING) fail(std::string("VTKHDF attribute ") + name + " is not a string");
        if (H5Tis_variable_str(type.get()) > 0) {
            char* value = nullptr;
            const Handle mem(H5Tcopy(H5T_C_S1), H5Tclose);
            H5Tset_size(mem.get(), H5T_VARIABLE);
            if (H5Aread(attr.get(), mem.get(), &value) < 0) fail(std::string("cannot read attribute ") + name);
            std::string out = value ? value : "";
            H5free_memory(value);
            return out;
        }
        const std::size_t size = H5Tget_size(type.get());
        std::string out(size, '\0');
        if (H5Aread(attr.get(), type.get(), out.data()) < 0) fail(std::string("cannot read attribute ") + name);
        return out.substr(0, out.find('\0'));
    }

    std::string linkName(hid_t group, hsize_t index) const {
        const ssize_t size = H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, index, nullptr, 0, H5P_DEFAULT);
        if (size < 0) fail("cannot list PointData");
        std::string name(static_cast<std::size_t>(size) + 1, '\0');
        if (H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, index, name.data(), name.size(), H5P_DEFAULT) < 0)
            fail("cannot list PointData");
        name.resize(static_cast<std::size_t>(size));
        return name;
    }
};

}  // namespace

PointCloud readVTKHDF(const std::string& path) { return Reader(path).read(); }

}  // namespace sphiros::io
