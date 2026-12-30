/// \file
/// VTKHDF output: the HDF5 skeleton on rank 0, then the per-point datasets through PDI decl_hdf5.
#include "io/vtkhdf_writer.hpp"

#include <hdf5.h>
#include <paraconf.h>
#include <pdi.h>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "particles/field_descriptors.hpp"

namespace sphiros::io {
namespace {

/// The VTK cell type of a single point (VTK_VERTEX): each Particle is one cell.
constexpr std::uint8_t kVtkVertex = 1;

/// The PDI data descriptor a point-data array of `components` components is exposed through.
const char* pointDataDescriptor(int components) {
    switch (components) {
        case 1: return "vtk_scalar";
        case 3: return "vtk_vector";
        case 6: return "vtk_sym_tensor";
        case 9: return "vtk_tensor";
        default:
            throw std::invalid_argument("writeVTKHDF: a point-data array has " + std::to_string(components) +
                                        " components; expected 1, 3, 6 or 9");
    }
}

/// The decl_hdf5 configuration. Every selectable field's dataset is declared from the descriptor
/// table, grouped by its padded component count, so one configuration serves every dimension and
/// every field selection.
std::string pdiConfiguration() {
    std::vector<std::string> names[10];
    for (const FieldDescriptor& f : kFieldDescriptors)
        if (writablePointData(f)) names[paddedComponents(f.kind)].emplace_back(f.name);
    auto alternation = [](const std::vector<std::string>& list) {
        std::string out;
        for (const auto& n : list) out += (out.empty() ? "" : "|") + n;
        return out;
    };
    std::string datasets =
        "      VTKHDF/Points:       {type: array, subtype: double, size: [$n_global, 3]}\n"
        "      VTKHDF/Connectivity: {type: array, subtype: int64,  size: $n_global}\n"
        "      VTKHDF/Offsets:      {type: array, subtype: int64,  size: '$n_global + $n_pieces'}\n"
        "      VTKHDF/Types:        {type: array, subtype: uint8,  size: $n_global}\n"
        "      VTKHDF/PointData/global_id: {type: array, subtype: int64, size: $n_global}\n"
        "      VTKHDF/PointData/part_id:   {type: array, subtype: int32, size: $n_global}\n"
        "      VTKHDF/PointData/rank:      {type: array, subtype: int32, size: $n_global}\n";
    for (int c : {1, 3, 6, 9}) {
        if (names[c].empty()) continue;
        const std::string size = c == 1 ? "$n_global" : "[$n_global, " + std::to_string(c) + "]";
        datasets += "      'VTKHDF/PointData/(" + alternation(names[c]) +
                    ")': {type: array, subtype: double, size: " + size + "}\n";
    }

    std::string writes =
        "      vtk_points:       {dataset: VTKHDF/Points, dataset_selection: {start: [$point_start, 0]}}\n"
        "      vtk_connectivity: {dataset: VTKHDF/Connectivity, dataset_selection: {start: $point_start}}\n"
        "      vtk_offsets:      {dataset: VTKHDF/Offsets, dataset_selection: {start: $offsets_start}}\n"
        "      vtk_types:        {dataset: VTKHDF/Types, dataset_selection: {start: $point_start}}\n"
        "      vtk_global_id:    {dataset: VTKHDF/PointData/global_id, dataset_selection: {start: $point_start}}\n"
        "      vtk_part_id:      {dataset: VTKHDF/PointData/part_id, dataset_selection: {start: $point_start}}\n"
        "      vtk_rank:         {dataset: VTKHDF/PointData/rank, dataset_selection: {start: $point_start}}\n"
        "      vtk_scalar:       {dataset: 'VTKHDF/PointData/${vtk_name}', dataset_selection: {start: $point_start}}\n";
    for (const char* d : {"vtk_vector", "vtk_sym_tensor", "vtk_tensor"})
        writes += std::string("      ") + d +
                  ": {dataset: 'VTKHDF/PointData/${vtk_name}', dataset_selection: {start: [$point_start, 0]}}\n";

    // The directories of the decl_hdf5 and mpi plugins, found by CMake (cmake/SPHirosDependencies.cmake).
    return "plugin_path: " SPHIROS_PDI_PLUGIN_PATH
           "\n"
           "logging: warn\n"
           "metadata:\n"
           "  vtk_comm: MPI_Comm\n"
           "  vtk_path_size: int\n"
           "  vtk_path: {type: array, subtype: char, size: $vtk_path_size}\n"
           "  vtk_name_size: int\n"
           "  vtk_name: {type: array, subtype: char, size: $vtk_name_size}\n"
           "  n_local: int64\n"
           "  n_global: int64\n"
           "  n_pieces: int64\n"
           "  point_start: int64\n"
           "  offsets_start: int64\n"
           "data:\n"
           "  vtk_points:       {type: array, subtype: double, size: [$n_local, 3]}\n"
           "  vtk_connectivity: {type: array, subtype: int64, size: $n_local}\n"
           "  vtk_offsets:      {type: array, subtype: int64, size: '$n_local + 1'}\n"
           "  vtk_types:        {type: array, subtype: uint8, size: $n_local}\n"
           "  vtk_global_id:    {type: array, subtype: int64, size: $n_local}\n"
           "  vtk_part_id:      {type: array, subtype: int32, size: $n_local}\n"
           "  vtk_rank:         {type: array, subtype: int32, size: $n_local}\n"
           "  vtk_scalar:       {type: array, subtype: double, size: $n_local}\n"
           "  vtk_vector:       {type: array, subtype: double, size: [$n_local, 3]}\n"
           "  vtk_sym_tensor:   {type: array, subtype: double, size: [$n_local, 6]}\n"
           "  vtk_tensor:       {type: array, subtype: double, size: [$n_local, 9]}\n"
           "plugins:\n"
           "  mpi:\n"
           "  decl_hdf5:\n"
           "    logging: warn\n"
           "    file: ${vtk_path}\n"
           "    communicator: $vtk_comm\n"
           "    collision_policy: write_into\n"
           "    datasets:\n" +
           datasets + "    write:\n" + writes;
}

PC_tree_t g_config;      ///< io's PDI configuration, parsed by PdiSession
bool g_session = false;  ///< whether a PdiSession exists

/// Throws "writeVTKHDF: PDI <what>: <PDI's message>" unless status is PDI_OK.
void check(PDI_status_t status, const char* what) {
    if (status != PDI_OK) throw std::runtime_error(std::string("writeVTKHDF: PDI ") + what + ": " + PDI_errmsg());
}

/// Exposes a value to PDI for the duration of the call: metadata keeps a copy, data is written.
template <class T>
void expose(const char* name, const T* value) {
    check(PDI_expose(name, const_cast<T*>(value), PDI_OUT), name);
}

/// Closes an HDF5 identifier on scope exit.
class Handle {
   public:
    /// Owns `id`, closed with `close` (negative: nothing to close).
    Handle(hid_t id, herr_t (*close)(hid_t)) : id_(id), close_(close) {}
    /// As above, throwing "cannot <what>" when the identifier is invalid.
    Handle(hid_t id, herr_t (*close)(hid_t), const std::string& what) : Handle(id, close) {
        if (id_ < 0) throw std::runtime_error("cannot " + what);
    }
    Handle(const Handle&)            = delete;  ///< not copyable: one owner per identifier
    Handle& operator=(const Handle&) = delete;  ///< not copyable: one owner per identifier
    /// Closes the identifier, if valid.
    ~Handle() {
        if (id_ >= 0) close_(id_);
    }
    hid_t get() const { return id_; }  ///< the identifier

   private:
    hid_t id_;                ///< the identifier (negative: invalid)
    herr_t (*close_)(hid_t);  ///< the HDF5 function that closes it
};

/// Writes a fixed-length string attribute `name` = value on an HDF5 object.
void stringAttribute(hid_t object, const char* name, const std::string& value) {
    const std::string what = std::string("write attribute ") + name;
    const Handle type(H5Tcopy(H5T_C_S1), H5Tclose, what);
    const Handle space(H5Screate(H5S_SCALAR), H5Sclose, what);
    if (H5Tset_size(type.get(), std::max<std::size_t>(value.size(), 1)) < 0 ||
        H5Tset_strpad(type.get(), H5T_STR_NULLPAD) < 0)
        throw std::runtime_error("cannot " + what);
    const Handle attr(H5Acreate2(object, name, type.get(), space.get(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose, what);
    if (H5Awrite(attr.get(), type.get(), value.c_str()) < 0) throw std::runtime_error("cannot " + what);
}

/// A dataset of `values`, with `columns` columns when columns > 1.
template <class T>
void dataset(hid_t group, const char* name, hid_t type, const std::vector<T>& values, hsize_t columns = 1) {
    const hsize_t dims[2]  = {values.size() / columns, columns};
    const std::string what = std::string("write dataset ") + name;
    const Handle space(H5Screate_simple(columns > 1 ? 2 : 1, dims, nullptr), H5Sclose, what);
    const Handle set(H5Dcreate2(group, name, type, space.get(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose, what);
    if (H5Dwrite(set.get(), type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) < 0)
        throw std::runtime_error("cannot " + what);
}

/// Rank 0's part: the file, its groups and attributes, the per-piece counts and the field data. When
/// no rank has a Particle, no rank writes through PDI, so the empty per-point datasets are made here.
void writeSkeleton(const std::string& path, const std::vector<std::int64_t>& counts, const StepInfo& info,
                   const std::vector<PointArray>& arrays) {
    const Handle file(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose, "create the file");
    const Handle root(H5Gcreate2(file.get(), "VTKHDF", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose,
                      "create group VTKHDF");
    const int version[2] = {2, 0};
    const hsize_t two    = 2;
    const Handle vspace(H5Screate_simple(1, &two, nullptr), H5Sclose, "write attribute Version");
    const Handle vattr(H5Acreate2(root.get(), "Version", H5T_NATIVE_INT, vspace.get(), H5P_DEFAULT, H5P_DEFAULT),
                       H5Aclose, "write attribute Version");
    if (H5Awrite(vattr.get(), H5T_NATIVE_INT, version) < 0) throw std::runtime_error("cannot write attribute Version");
    stringAttribute(root.get(), "Type", "UnstructuredGrid");
    stringAttribute(root.get(), "Units", info.units);
    dataset(root.get(), "NumberOfPoints", H5T_NATIVE_INT64, counts);
    dataset(root.get(), "NumberOfCells", H5T_NATIVE_INT64, counts);
    dataset(root.get(), "NumberOfConnectivityIds", H5T_NATIVE_INT64, counts);
    const Handle point_data(H5Gcreate2(root.get(), "PointData", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose,
                            "create group PointData");
    const Handle field_data(H5Gcreate2(root.get(), "FieldData", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose,
                            "create group FieldData");
    dataset(field_data.get(), "TimeValue", H5T_NATIVE_DOUBLE, std::vector<double>{info.time});
    dataset(field_data.get(), "Step", H5T_NATIVE_INT64, std::vector<std::int64_t>{info.step});
    for (const auto& [name, value] : info.field_data)
        dataset(field_data.get(), name.c_str(), H5T_NATIVE_DOUBLE, std::vector<double>{value});
    if (std::accumulate(counts.begin(), counts.end(), std::int64_t(0)) > 0) return;
    dataset(root.get(), "Points", H5T_NATIVE_DOUBLE, std::vector<double>{}, 3);
    dataset(root.get(), "Connectivity", H5T_NATIVE_INT64, std::vector<std::int64_t>{});
    dataset(root.get(), "Offsets", H5T_NATIVE_INT64, std::vector<std::int64_t>(counts.size(), 0));
    dataset(root.get(), "Types", H5T_NATIVE_UINT8, std::vector<std::uint8_t>{});
    dataset(point_data.get(), "global_id", H5T_NATIVE_INT64, std::vector<std::int64_t>{});
    dataset(point_data.get(), "part_id", H5T_NATIVE_INT32, std::vector<std::int32_t>{});
    dataset(point_data.get(), "rank", H5T_NATIVE_INT32, std::vector<std::int32_t>{});
    for (const PointArray& a : arrays)
        dataset(point_data.get(), a.name.c_str(), H5T_NATIVE_DOUBLE, std::vector<double>{}, a.components);
}

}  // namespace

PdiSession::PdiSession() {
    if (g_session) throw std::logic_error("PdiSession: only one may exist at a time");
    const PC_errhandler_t previous = PC_errhandler(PC_NULL_HANDLER);
    g_config                       = PC_parse_string(pdiConfiguration().c_str());
    PC_errhandler(previous);
    if (PC_status(g_config)) throw std::logic_error("PdiSession: io's PDI configuration does not parse");
    PDI_errhandler(PDI_NULL_HANDLER);
    if (PDI_init(g_config) != PDI_OK) {
        const std::string message = PDI_errmsg();
        PC_tree_destroy(&g_config);
        throw std::runtime_error("PdiSession: PDI init: " + message);
    }
    g_session = true;
}

PdiSession::~PdiSession() {
    PDI_finalize();
    PC_tree_destroy(&g_config);
    g_session = false;
}

void writeVTKHDF(const std::string& path, const Piece& piece, const StepInfo& info, MPI_Comm comm) {
    if (!g_session) throw std::logic_error("writeVTKHDF: no PdiSession");
    int rank = 0, ranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ranks);

    const std::int64_t n_local = static_cast<std::int64_t>(piece.n);
    std::int64_t point_start = 0, n_global = 0;
    MPI_Exscan(&n_local, &point_start, 1, MPI_INT64_T, MPI_SUM, comm);
    if (rank == 0) point_start = 0;  // MPI_Exscan leaves rank 0's result undefined
    MPI_Allreduce(&n_local, &n_global, 1, MPI_INT64_T, MPI_SUM, comm);
    std::vector<std::int64_t> counts(rank == 0 ? ranks : 0);
    MPI_Gather(&n_local, 1, MPI_INT64_T, counts.data(), 1, MPI_INT64_T, 0, comm);

    // The skeleton, then every rank learns whether it was written.
    std::string error;
    for (const PointArray& a : piece.arrays)
        pointDataDescriptor(a.components);  // refuse a bad component count on every rank, before any I/O
    if (rank == 0) try {
            writeSkeleton(path, counts, info, piece.arrays);
        } catch (const std::exception& e) {
            error = e.what();
        }
    int failed = error.empty() ? 0 : 1;
    MPI_Bcast(&failed, 1, MPI_INT, 0, comm);
    if (failed) throw std::runtime_error(path + ": " + (rank == 0 ? error : "rank 0 could not write the skeleton"));

    // The per-point datasets through PDI, by the ranks that have Particles only: decl_hdf5 1.13 cannot
    // select an empty hyperslab (H5Sget_select_bounds fails), so an empty rank would fail while the
    // others wait in the collective write. An empty piece's one Offsets entry is 0, the HDF5 fill
    // value of the elements nobody writes. Connectivity and Offsets are local to the piece.
    MPI_Comm writers = MPI_COMM_NULL;
    MPI_Comm_split(comm, piece.n > 0 ? 0 : MPI_UNDEFINED, rank, &writers);
    if (writers == MPI_COMM_NULL) return;
    struct FreeComm {
        MPI_Comm& c;
        ~FreeComm() { MPI_Comm_free(&c); }
    } free_writers{writers};
    std::vector<std::int64_t> connectivity(piece.n), offsets(piece.n + 1);
    std::iota(connectivity.begin(), connectivity.end(), std::int64_t(0));
    std::iota(offsets.begin(), offsets.end(), std::int64_t(0));
    const std::vector<std::uint8_t> types(piece.n, kVtkVertex);
    const std::vector<std::int32_t> owner(piece.n, static_cast<std::int32_t>(rank));  // the rank of each Particle
    const std::int64_t n_pieces = ranks, offsets_start = point_start + rank;
    const int path_size = static_cast<int>(path.size());

    expose("vtk_comm", &writers);
    expose("vtk_path_size", &path_size);
    expose("vtk_path", path.data());
    expose("n_local", &n_local);
    expose("n_global", &n_global);
    expose("n_pieces", &n_pieces);
    expose("point_start", &point_start);
    expose("offsets_start", &offsets_start);
    expose("vtk_points", piece.points);
    expose("vtk_connectivity", connectivity.data());
    expose("vtk_offsets", offsets.data());
    expose("vtk_types", types.data());
    expose("vtk_global_id", piece.global_id);
    expose("vtk_part_id", piece.part_id);
    expose("vtk_rank", owner.data());
    for (const PointArray& a : piece.arrays) {
        const char* descriptor = pointDataDescriptor(a.components);
        const int name_size    = static_cast<int>(a.name.size());
        expose("vtk_name_size", &name_size);
        expose("vtk_name", a.name.data());
        expose(descriptor, a.values);
    }
}

}  // namespace sphiros::io
