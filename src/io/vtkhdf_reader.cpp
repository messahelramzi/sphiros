/// \file
/// VTKHDF reading through the HDF5 C API. Serial: the rank that creates the initial Particles
/// reads the whole file; the one-time partition distributes them.
#include "io/vtkhdf_reader.hpp"

#include <hdf5.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sphiros::io {
namespace {

/// Closes an HDF5 identifier on scope exit.
class Handle {
   public:
    /// Owns `id`, closed with `close` (negative: nothing to close).
    Handle(hid_t id, herr_t (*close)(hid_t)) : id_(id), close_(close) {}
    Handle(const Handle&)            = delete;  ///< not copyable: one owner per identifier
    Handle& operator=(const Handle&) = delete;  ///< not copyable: one owner per identifier
    /// Closes the identifier, if valid.
    ~Handle() {
        if (id_ >= 0) close_(id_);
    }
    hid_t get() const { return id_; }        ///< the identifier
    bool valid() const { return id_ >= 0; }  ///< whether HDF5 returned a valid identifier

   private:
    hid_t id_;                ///< the identifier (negative: invalid)
    herr_t (*close_)(hid_t);  ///< the HDF5 function that closes it
};

/// Silences HDF5's automatic error printing while a reader runs; the reader reports errors itself.
class QuietErrors {
   public:
    /// Saves HDF5's error handler and switches it off.
    QuietErrors() {
        H5Eget_auto2(H5E_DEFAULT, &func_, &data_);
        H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    }
    QuietErrors(const QuietErrors&)            = delete;  ///< not copyable: restores once
    QuietErrors& operator=(const QuietErrors&) = delete;  ///< not copyable: restores once
    /// Restores the saved error handler.
    ~QuietErrors() { H5Eset_auto2(H5E_DEFAULT, func_, data_); }

   private:
    H5E_auto2_t func_ = nullptr;  ///< the saved error handler
    void* data_       = nullptr;  ///< the saved handler's client data
};

/// Reads one VTKHDF UnstructuredGrid file in two phases: the point count, then a block of rows.
class Reader {
   public:
    /// A reader of the file at `path`; nothing is opened yet.
    explicit Reader(std::string path) : path_(std::move(path)) {}

    /// Phase 1: the global point count.
    std::size_t count() {
        open();
        return count_;
    }

    /// Phase 2: the data, all of it or a block.
    PointCloud read(std::optional<RowRange> rows) {
        open();
        const RowRange range = rows.value_or(RowRange{0, count_});
        if (range.first > count_ || range.count > count_ - range.first)
            fail("rows [" + std::to_string(range.first) + ", " + std::to_string(range.first + range.count) +
                 ") lie outside the " + std::to_string(count_) + " points");
        PointCloud cloud;
        std::size_t cols = 0;
        cloud.points     = readDataset(root_->get(), "Points", "Points", range, cols, count_);
        if (cols != 3) fail("Points has " + std::to_string(cols) + " columns, expected 3");

        const Handle data(H5Gopen2(root_->get(), "PointData", H5P_DEFAULT), H5Gclose);
        if (data.valid())
            for (const std::string& name : linkNames(data.get(), "PointData")) {
                PointCloud::Array array;
                std::size_t components = 0;
                array.values           = readDataset(data.get(), name, "PointData/" + name, range, components, count_);
                array.components       = static_cast<int>(components);
                cloud.point_data[name] = std::move(array);
            }
        const Handle field(H5Gopen2(root_->get(), "FieldData", H5P_DEFAULT), H5Gclose);
        if (field.valid())
            for (const std::string& name : linkNames(field.get(), "FieldData")) {
                std::size_t rows_all = 0, cols_all = 0;
                cloud.field_data[name] = readWhole(field.get(), name, "FieldData/" + name, rows_all, cols_all);
            }
        return cloud;
    }

   private:
    std::string path_;            ///< the file
    QuietErrors quiet_;           ///< HDF5's error printing is off while the reader lives
    std::optional<Handle> file_;  ///< the open file, after open()
    std::optional<Handle> root_;  ///< its VTKHDF group, after open()
    std::size_t count_ = 0;       ///< the global point count, after open()

    /// Opens the file and its VTKHDF group, checks the type, and reads the point count.
    void open() {
        if (root_) return;
        file_.emplace(H5Fopen(path_.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
        if (!file_->valid()) fail("cannot open as HDF5");
        Handle& group = root_.emplace(H5Gopen2(file_->get(), "VTKHDF", H5P_DEFAULT), H5Gclose);
        if (!group.valid()) fail("no VTKHDF group");
        const hid_t root       = group.get();
        const std::string type = stringAttribute(root, "Type");
        if (type != "UnstructuredGrid") fail("VTKHDF Type is '" + type + "', expected 'UnstructuredGrid'");
        if (H5Lexists(root, "Steps", H5P_DEFAULT) > 0)
            fail("a time series (VTKHDF Steps group); give a single-step file");
        std::size_t pieces = 0, count_cols = 0;
        const std::vector<double> per_piece = readWhole(root, "NumberOfPoints", "NumberOfPoints", pieces, count_cols);
        if (count_cols != 1) fail("NumberOfPoints is not one-dimensional");
        for (const double c : per_piece) {
            if (!(c >= 0) || c != std::floor(c)) fail("NumberOfPoints holds " + std::to_string(c) + ", not a count");
            count_ += static_cast<std::size_t>(c);
        }
    }

    /// Throws FileError "<path>: <what>".
    [[noreturn]] void fail(const std::string& what) const { throw FileError(path_ + ": " + what); }

    /// The shape (rows, cols) of a one- or two-dimensional dataset's space; cols is 1 for 1-D.
    void shape(const Handle& space, const std::string& label, std::size_t& rows, std::size_t& cols) const {
        if (!space.valid()) fail("cannot read the shape of " + label);
        const int rank = H5Sget_simple_extent_ndims(space.get());
        if (rank < 1 || rank > 2) fail(label + " has rank " + std::to_string(rank) + ", expected 1 or 2");
        hsize_t dims[2] = {0, 1};
        H5Sget_simple_extent_dims(space.get(), dims, nullptr);
        rows = static_cast<std::size_t>(dims[0]);
        cols = rank == 2 ? static_cast<std::size_t>(dims[1]) : 1;
    }

    /// A whole one- or two-dimensional dataset as doubles, with its shape.
    std::vector<double> readWhole(hid_t group, const std::string& name, const std::string& label, std::size_t& rows,
                                  std::size_t& cols) const {
        const Handle set(H5Dopen2(group, name.c_str(), H5P_DEFAULT), H5Dclose);
        if (!set.valid()) fail("no dataset " + label);
        const Handle space(H5Dget_space(set.get()), H5Sclose);
        shape(space, label, rows, cols);
        std::vector<double> values(rows * cols);
        if (!values.empty() && H5Dread(set.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) < 0)
            fail("cannot read " + label + " as numbers");
        return values;
    }

    /// Rows `range` of a per-point dataset (expected_rows rows in all) as doubles; cols is set.
    std::vector<double> readDataset(hid_t group, const std::string& name, const std::string& label,
                                    const RowRange& range, std::size_t& cols, std::size_t expected_rows) const {
        const Handle set(H5Dopen2(group, name.c_str(), H5P_DEFAULT), H5Dclose);
        if (!set.valid()) fail("no dataset " + label);
        const Handle space(H5Dget_space(set.get()), H5Sclose);
        std::size_t rows = 0;
        shape(space, label, rows, cols);
        if (rows != expected_rows)
            fail(label + " has " + std::to_string(rows) + " rows, expected " + std::to_string(expected_rows));
        std::vector<double> values(range.count * cols);
        if (values.empty()) return values;
        const int rank         = H5Sget_simple_extent_ndims(space.get());
        const hsize_t start[2] = {range.first, 0}, count[2] = {range.count, cols};
        if (H5Sselect_hyperslab(space.get(), H5S_SELECT_SET, start, nullptr, count, nullptr) < 0)
            fail("cannot select rows of " + label);
        const Handle memory(H5Screate_simple(rank, count, nullptr), H5Sclose);
        if (H5Dread(set.get(), H5T_NATIVE_DOUBLE, memory.get(), space.get(), H5P_DEFAULT, values.data()) < 0)
            fail("cannot read " + label + " as numbers");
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

    /// The names of a group's links, in name order.
    std::vector<std::string> linkNames(hid_t group, const std::string& label) const {
        H5G_info_t info{};
        if (H5Gget_info(group, &info) < 0) fail("cannot list " + label);
        std::vector<std::string> names;
        for (hsize_t k = 0; k < info.nlinks; ++k) {
            const ssize_t size = H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, k, nullptr, 0, H5P_DEFAULT);
            if (size < 0) fail("cannot list " + label);
            std::string name(static_cast<std::size_t>(size) + 1, '\0');
            if (H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, k, name.data(), name.size(), H5P_DEFAULT) <
                0)
                fail("cannot list " + label);
            name.resize(static_cast<std::size_t>(size));
            names.push_back(std::move(name));
        }
        return names;
    }
};

}  // namespace

std::size_t countVTKHDFPoints(const std::string& path) { return Reader(path).count(); }

PointCloud readVTKHDF(const std::string& path, std::optional<RowRange> rows) { return Reader(path).read(rows); }

}  // namespace sphiros::io
