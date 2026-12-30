// io::readVTKHDF: every piece of a VTKHDF UnstructuredGrid, in file order, with every
// point-data array as doubles; and the whole path from a YAML `particles.file` entry to Particles.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <filesystem>
#include <fstream>
#include <string>

#include "input/initial_particles.hpp"
#include "io/vtkhdf_reader.hpp"
#include "vtkhdf_fixture.hpp"

namespace {

using sphiros::PointCloud;
using sphiros::io::FileError;
using sphiros::io::readVTKHDF;
using sphiros::test::writeVTKHDF;

class VTKHDFReader : public testing::Test {
   protected:
    void SetUp() override {
        dir_ = std::filesystem::temp_directory_path() /
               ("sphiros_vtkhdf_" + std::string(testing::UnitTest::GetInstance()->current_test_info()->name()));
        std::filesystem::create_directories(dir_);
    }
    void TearDown() override { std::filesystem::remove_all(dir_); }
    std::string path(const std::string& name) const { return (dir_ / name).string(); }

    std::filesystem::path dir_;
};

// Two pieces, as two ranks would write them.
std::vector<PointCloud> twoPieces() {
    PointCloud a, b;
    a.points               = {0.0, 0.0, 0.0, 1.0, 0.5, 0.0};
    a.point_data["partId"] = {1, {1, 2}};
    a.point_data["rho"]    = {1, {1.0, 1.25}};
    a.point_data["eint"]   = {1, {2.0, 3.0}};
    a.point_data["v"]      = {3, {0.1, 0.2, 0.0, 0.3, 0.4, 0.0}};
    b.points               = {2.0, 1.5, 0.0};
    b.point_data["partId"] = {1, {2}};
    b.point_data["rho"]    = {1, {0.5}};
    b.point_data["eint"]   = {1, {4.0}};
    b.point_data["v"]      = {3, {0.5, 0.6, 0.0}};
    return {a, b};
}

TEST_F(VTKHDFReader, ReadsEveryPieceInFileOrderWithEveryArray) {
    writeVTKHDF(path("two.vtkhdf"), twoPieces(), {}, {"partId"}, /*float_points=*/true);
    const PointCloud c = readVTKHDF(path("two.vtkhdf"));
    ASSERT_EQ(c.size(), 3u);
    EXPECT_EQ(c.points, (std::vector<double>{0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 2.0, 1.5, 0.0}));
    ASSERT_EQ(c.point_data.size(), 4u);
    EXPECT_EQ(c.point_data.at("partId").components, 1);
    EXPECT_EQ(c.point_data.at("partId").values, (std::vector<double>{1, 2, 2}));  // int32 on disk
    EXPECT_EQ(c.point_data.at("rho").values, (std::vector<double>{1.0, 1.25, 0.5}));
    EXPECT_EQ(c.point_data.at("v").components, 3);
    EXPECT_EQ(c.point_data.at("v").values, (std::vector<double>{0.1, 0.2, 0.0, 0.3, 0.4, 0.0, 0.5, 0.6, 0.0}));
}

TEST_F(VTKHDFReader, AcceptsAFixedLengthTypeAttribute) {
    writeVTKHDF(path("fixed.vtkhdf"), twoPieces(), {"UnstructuredGrid", false});
    EXPECT_EQ(readVTKHDF(path("fixed.vtkhdf")).size(), 3u);
}

std::string errorFor(const std::string& file) {
    try {
        (void)readVTKHDF(file);
    } catch (const FileError& e) {
        return e.what();
    }
    return "<no error>";
}

TEST_F(VTKHDFReader, RejectsFilesThatAreNotAVTKHDFUnstructuredGrid) {
    std::ofstream(path("text.vtkhdf")) << "not hdf5\n";
    EXPECT_EQ(errorFor(path("text.vtkhdf")), path("text.vtkhdf") + ": cannot open as HDF5");
    EXPECT_EQ(errorFor(path("missing.vtkhdf")), path("missing.vtkhdf") + ": cannot open as HDF5");
    writeVTKHDF(path("poly.vtkhdf"), twoPieces(), {"PolyData", true});
    EXPECT_EQ(errorFor(path("poly.vtkhdf")),
              path("poly.vtkhdf") + ": VTKHDF Type is 'PolyData', expected 'UnstructuredGrid'");
    writeVTKHDF(path("series.vtkhdf"), twoPieces(), {"UnstructuredGrid", true, /*steps=*/true});
    EXPECT_EQ(errorFor(path("series.vtkhdf")),
              path("series.vtkhdf") + ": a time series (VTKHDF Steps group); give a single-step file");
}

TEST_F(VTKHDFReader, AYamlFileEntryBecomesParticles) {
    writeVTKHDF(path("core.vtkhdf"), twoPieces(), {}, {"partId"});
    std::ofstream(path("run.yaml")) << R"(
simulation:       {name: t, dimension: 2}
eos:              [ {name: gas, type: IdealGas, gamma: 1.4} ]
material_models:  [ {name: inv, type: Inviscid} ]
parts:            [ {name: core, eos: gas, material_model: inv}, {name: shell, eos: gas, material_model: inv} ]
particles:
  file: {path: core.vtkhdf, part_field: partId, part_map: {1: {part: core, mass: 0.5}, 2: {part: shell, mass: 0.25}}}
solver:           {kernel: {type: gaussian}}
time_integration: {cfl: 0.3, end_time: 1.0}
)";
    const auto in = sphiros::input::parseFile(path("run.yaml"));
    ASSERT_TRUE(in.file_source.has_value());
    EXPECT_EQ(in.file_source->path, path("core.vtkhdf"));  // relative to the YAML file
    const PointCloud cloud = readVTKHDF(in.file_source->path);
    const auto p           = sphiros::input::buildParticles<2>(in, &cloud);
    ASSERT_EQ(p.n_owned(), 3u);
    const auto mass = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.mass);
    const auto part = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.part_id);
    const auto eint = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.eint);
    const auto x    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x);
    EXPECT_EQ(mass(0), 0.5);
    EXPECT_EQ(mass(1), 0.25);
    EXPECT_EQ(mass(2), 0.25);
    EXPECT_EQ(part(0), 0);
    EXPECT_EQ(part(2), 1);
    EXPECT_EQ(eint(2), 4.0);
    EXPECT_EQ(x(2, 1), 1.5);
}

}  // namespace
