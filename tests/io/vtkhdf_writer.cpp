// VTKHDF output: Particles written through the staging, the HDF5 skeleton
// and PDI decl_hdf5, then read back with the HDF5 C API and checked against the VTKHDF 2.0
// UnstructuredGrid layout. Runs on 1 rank and on 2 ranks (rank 1 then holds an empty piece in one test).
#include <gtest/gtest.h>

#include <hdf5.h>
#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "io/vtkhdf_reader.hpp"
#include "io/vtkhdf_staging.hpp"
#include "particles/particles.hpp"

namespace {

using sphiros::FieldId;
using sphiros::Particles;
using sphiros::Real;

class PdiEnvironment : public ::testing::Environment {
   public:
    void SetUp() override { session_ = std::make_unique<sphiros::io::PdiSession>(); }
    void TearDown() override { session_.reset(); }

   private:
    std::unique_ptr<sphiros::io::PdiSession> session_;
};
const auto* const kPdi = ::testing::AddGlobalTestEnvironment(new PdiEnvironment);

int rank() {
    int r = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    return r;
}
int ranks() {
    int r = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &r);
    return r;
}

/// The value of a field, a function of the global id g and the component k (an independent oracle).
Real valueOf(FieldId id, std::int64_t g, int k) { return 100.0 * static_cast<int>(id) + 10.0 * g + k + 0.5; }

/// n Particles on this rank with global ids from `first`; every field holds valueOf, part_id = g % 3.
template <int D>
Particles<D> filled(std::size_t n, std::int64_t first, sphiros::ParticleOptions options = {}) {
    Particles<D> p(n + 2, options);  // capacity above size: only the Owned rows are written
    p.setCounts(n, 0);
    p.assignGlobalIds(first);
    p.forEachField([&](const sphiros::FieldDescriptor& d, auto& view) {
        using V = std::remove_cvref_t<decltype(view)>;
        if (!p.allocated(d.group) || view.extent(0) == 0) return;
        auto h = Kokkos::create_mirror_view(view);
        for (std::size_t i = 0; i < n; ++i) {
            const std::int64_t g = first + static_cast<std::int64_t>(i);
            if constexpr (std::is_same_v<typename V::value_type, Real>) {
                if constexpr (V::rank == 1)
                    h(i) = valueOf(d.id, g, 0);
                else if constexpr (V::rank == 2) {
                    for (std::size_t k = 0; k < h.extent(1); ++k) h(i, k) = valueOf(d.id, g, static_cast<int>(k));
                } else {
                    for (int a = 0; a < D; ++a)
                        for (int b = 0; b < D; ++b) h(i, a, b) = valueOf(d.id, g, 3 * a + b);
                }
            } else if constexpr (std::is_same_v<typename V::value_type, int>) {
                h(i) = static_cast<int>(g % 3);
            }
        }
        if constexpr (!std::is_same_v<typename V::value_type, std::int64_t>) Kokkos::deep_copy(view, h);
    });
    return p;
}

template <class T>
std::vector<T> readDataset(hid_t file, const std::string& name, hid_t type, std::vector<hsize_t>* dims = nullptr) {
    const hid_t set = H5Dopen2(file, name.c_str(), H5P_DEFAULT);
    EXPECT_GE(set, 0) << name;
    const hid_t space = H5Dget_space(set);
    std::vector<hsize_t> d(H5Sget_simple_extent_ndims(space));
    H5Sget_simple_extent_dims(space, d.data(), nullptr);
    std::vector<T> out(H5Sget_simple_extent_npoints(space));
    if (!out.empty()) H5Dread(set, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    H5Sclose(space);
    H5Dclose(set);
    if (dims) *dims = d;
    return out;
}

std::string stringAttribute(hid_t file, const char* name) {
    const hid_t group = H5Gopen2(file, "VTKHDF", H5P_DEFAULT);
    const hid_t attr  = H5Aopen(group, name, H5P_DEFAULT);
    const hid_t type  = H5Aget_type(attr);
    std::string s(H5Tget_size(type), '\0');
    H5Aread(attr, type, s.data());
    H5Tclose(type);
    H5Aclose(attr);
    H5Gclose(group);
    return s.substr(0, s.find('\0'));
}

std::string tempPath(const std::string& name) {
    return ::testing::TempDir() + "sphiros_" + name + "_" + std::to_string(ranks()) + ".vtkhdf";
}

/// Rank r holds count(r) Particles; global ids are contiguous in rank order.
template <int D>
void writeAndCheck(const std::string& name, std::size_t (*count)(int), const std::vector<FieldId>& fields,
                   sphiros::ParticleOptions options = {}) {
    std::int64_t first = 0;
    for (int r = 0; r < rank(); ++r) first += static_cast<std::int64_t>(count(r));
    std::int64_t total = 0;
    for (int r = 0; r < ranks(); ++r) total += static_cast<std::int64_t>(count(r));
    Particles<D> p         = filled<D>(count(rank()), first, options);
    const std::string path = tempPath(name);
    sphiros::io::VTKHDFStaging<D> staging;
    staging.write(p, fields, {0.125, 42, "SI"}, path, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank() != 0) return;

    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    ASSERT_GE(file, 0);
    EXPECT_EQ(stringAttribute(file, "Type"), "UnstructuredGrid");
    EXPECT_EQ(stringAttribute(file, "Units"), "SI");
    std::vector<std::int64_t> expected_counts;
    for (int r = 0; r < ranks(); ++r) expected_counts.push_back(static_cast<std::int64_t>(count(r)));
    EXPECT_EQ(readDataset<std::int64_t>(file, "VTKHDF/NumberOfPoints", H5T_NATIVE_INT64), expected_counts);
    EXPECT_EQ(readDataset<std::int64_t>(file, "VTKHDF/NumberOfCells", H5T_NATIVE_INT64), expected_counts);
    EXPECT_EQ(readDataset<double>(file, "VTKHDF/FieldData/TimeValue", H5T_NATIVE_DOUBLE), std::vector<double>{0.125});
    EXPECT_EQ(readDataset<std::int64_t>(file, "VTKHDF/FieldData/Step", H5T_NATIVE_INT64),
              std::vector<std::int64_t>{42});

    // Per-piece connectivity: piece r's offsets 0..n_r, connectivity 0..n_r-1, all VTK_VERTEX.
    std::vector<std::int64_t> offsets, connectivity;
    for (int r = 0; r < ranks(); ++r) {
        for (std::size_t i = 0; i <= count(r); ++i) offsets.push_back(static_cast<std::int64_t>(i));
        for (std::size_t i = 0; i < count(r); ++i) connectivity.push_back(static_cast<std::int64_t>(i));
    }
    EXPECT_EQ(readDataset<std::int64_t>(file, "VTKHDF/Offsets", H5T_NATIVE_INT64), offsets);
    EXPECT_EQ(readDataset<std::int64_t>(file, "VTKHDF/Connectivity", H5T_NATIVE_INT64), connectivity);
    EXPECT_EQ(readDataset<std::uint8_t>(file, "VTKHDF/Types", H5T_NATIVE_UINT8), std::vector<std::uint8_t>(total, 1));

    const auto gid = readDataset<std::int64_t>(file, "VTKHDF/PointData/global_id", H5T_NATIVE_INT64);
    const auto pid = readDataset<std::int32_t>(file, "VTKHDF/PointData/part_id", H5T_NATIVE_INT32);
    ASSERT_EQ(gid.size(), static_cast<std::size_t>(total));
    for (std::int64_t g = 0; g < total; ++g) {
        EXPECT_EQ(gid[g], g);
        EXPECT_EQ(pid[g], g % 3);
    }
    // Each piece's rows carry the rank that wrote them.
    std::vector<std::int32_t> expected_rank;
    for (int r = 0; r < ranks(); ++r) expected_rank.insert(expected_rank.end(), count(r), r);
    EXPECT_EQ(readDataset<std::int32_t>(file, "VTKHDF/PointData/rank", H5T_NATIVE_INT32), expected_rank);
    std::vector<hsize_t> dims;
    const auto points = readDataset<double>(file, "VTKHDF/Points", H5T_NATIVE_DOUBLE, &dims);
    EXPECT_EQ(dims, (std::vector<hsize_t>{static_cast<hsize_t>(total), 3}));
    for (std::int64_t g = 0; g < total; ++g)
        for (int k = 0; k < 3; ++k)
            EXPECT_EQ(points[3 * g + k], k < D ? valueOf(FieldId::x, g, k) : 0.0) << g << "," << k;
    H5Fclose(file);
}

std::size_t fourEach(int) { return 4; }
std::size_t threeThenEmpty(int r) { return r == 0 ? 3 : 0; }

TEST(VTKHDFWriter, TheSkeletonConnectivityAndAlwaysWrittenFieldsIn1D) { writeAndCheck<1>("always_1d", fourEach, {}); }
TEST(VTKHDFWriter, EmptyPiecesAreAllowed) { writeAndCheck<2>("empty_piece", threeThenEmpty, {FieldId::rho}); }
std::size_t none(int) { return 0; }
TEST(VTKHDFWriter, AStoreWithNoParticlesAnywhereStillGivesAValidFile) {
    writeAndCheck<3>("all_empty", none, {FieldId::rho, FieldId::v});
}

/// The selected fields, padded: scalars [N], vectors [N, 3], symmetric tensors [N, 6] in VTK order,
/// the full tensor [N, 9] row-major.
template <int D>
void expectSelectedFields() {
    sphiros::ParticleOptions options;
    options.gradient_group            = true;
    options.evolved_stress_group      = true;
    const std::vector<FieldId> fields = {FieldId::rho, FieldId::p, FieldId::v, FieldId::s, FieldId::grad_v};
    writeAndCheck<D>("fields_" + std::to_string(D) + "d", fourEach, fields, options);
    if (rank() != 0) return;
    const std::string path   = tempPath("fields_" + std::to_string(D) + "d");
    const hid_t file         = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    const std::int64_t total = 4 * ranks();
    std::vector<hsize_t> dims;
    for (FieldId id : {FieldId::rho, FieldId::p}) {
        const auto values = readDataset<double>(file, "VTKHDF/PointData/" + std::string(sphiros::descriptor(id).name),
                                                H5T_NATIVE_DOUBLE, &dims);
        EXPECT_EQ(dims, std::vector<hsize_t>{static_cast<hsize_t>(total)});
        for (std::int64_t g = 0; g < total; ++g) EXPECT_EQ(values[g], valueOf(id, g, 0));
    }
    const auto v = readDataset<double>(file, "VTKHDF/PointData/v", H5T_NATIVE_DOUBLE, &dims);
    EXPECT_EQ(dims, (std::vector<hsize_t>{static_cast<hsize_t>(total), 3}));
    for (std::int64_t g = 0; g < total; ++g)
        for (int k = 0; k < 3; ++k) EXPECT_EQ(v[3 * g + k], k < D ? valueOf(FieldId::v, g, k) : 0.0);

    // Ours: D=1 (xx); D=2 (xx, yy, xy); D=3 (xx, yy, zz, xy, xz, yz). VTK: (xx, yy, zz, xy, yz, xz).
    const std::vector<std::vector<int>> ours_in_vtk = {
        {0, -1, -1, -1, -1, -1}, {0, 1, -1, 2, -1, -1}, {0, 1, 2, 3, 5, 4}};
    const auto s = readDataset<double>(file, "VTKHDF/PointData/s", H5T_NATIVE_DOUBLE, &dims);
    EXPECT_EQ(dims, (std::vector<hsize_t>{static_cast<hsize_t>(total), 6}));
    for (std::int64_t g = 0; g < total; ++g)
        for (int c = 0; c < 6; ++c) {
            const int ours = ours_in_vtk[D - 1][c];
            EXPECT_EQ(s[6 * g + c], ours < 0 ? 0.0 : valueOf(FieldId::s, g, ours)) << g << "," << c;
        }
    const auto gv = readDataset<double>(file, "VTKHDF/PointData/grad_v", H5T_NATIVE_DOUBLE, &dims);
    EXPECT_EQ(dims, (std::vector<hsize_t>{static_cast<hsize_t>(total), 9}));
    for (std::int64_t g = 0; g < total; ++g)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                EXPECT_EQ(gv[9 * g + 3 * a + b], a < D && b < D ? valueOf(FieldId::grad_v, g, 3 * a + b) : 0.0);
    H5Fclose(file);
}

TEST(VTKHDFWriter, SelectedFieldsArePaddedIn1D) { expectSelectedFields<1>(); }
TEST(VTKHDFWriter, SelectedFieldsArePaddedIn2D) { expectSelectedFields<2>(); }
TEST(VTKHDFWriter, SelectedFieldsArePaddedIn3D) { expectSelectedFields<3>(); }

TEST(VTKHDFWriter, TheReaderReadsTheOutputBack) {
    writeAndCheck<2>("round_trip", fourEach, {FieldId::rho, FieldId::v});
    if (rank() != 0) return;
    const sphiros::PointCloud cloud = sphiros::io::readVTKHDF(tempPath("round_trip"));
    EXPECT_EQ(cloud.size(), static_cast<std::size_t>(4 * ranks()));
    EXPECT_EQ(cloud.point_data.at("rho").values[3], valueOf(FieldId::rho, 3, 0));
    EXPECT_EQ(cloud.point_data.at("v").components, 3);
}

TEST(VTKHDFWriter, AFieldThatIsNotSelectableIsRefused) {
    Particles<1> p = filled<1>(2, 0);
    sphiros::io::VTKHDFStaging<1> staging;
    EXPECT_THROW(staging.write(p, {FieldId::rho_half}, {}, tempPath("refused"), MPI_COMM_WORLD), std::invalid_argument);
}

}  // namespace
