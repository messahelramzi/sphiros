// The output observer in the time loop (spec §10, §11, build ticket 10), with hand-made rates: which
// steps write a file, the file names, the ParaView .series index, and every.time landing each file on
// its time exactly.
#include <gtest/gtest.h>

#include <hdf5.h>
#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "driver/output_observer.hpp"
#include "driver/time_loop.hpp"
#include "io/vtkhdf_writer.hpp"
#include "particles/particles.hpp"

namespace {

using sphiros::Clock;
using sphiros::FieldId;
using sphiros::Particles;
using sphiros::ProjectionMode;
using sphiros::Real;

class PdiEnvironment : public ::testing::Environment {
   public:
    void SetUp() override { session_ = std::make_unique<sphiros::io::PdiSession>(); }
    void TearDown() override { session_.reset(); }

   private:
    std::unique_ptr<sphiros::io::PdiSession> session_;
};
const auto* const kPdi = ::testing::AddGlobalTestEnvironment(new PdiEnvironment);

struct Stats {
    Real min_h_over_vsig;
};

/// dρ/dt = 1, so ρ = 1 + t at every observation: each file's ρ names its time.
struct LinearDensity {
    Stats computeRates(Particles<1>& p) {
        Kokkos::deep_copy(p.drhodt, 1.0);
        Kokkos::deep_copy(p.dudt, 0.0);
        Kokkos::deep_copy(p.dvdt, 0.0);
        return {1.0};
    }
    void project(Particles<1>&, ProjectionMode) {}
};

Particles<1> threeParticles() {
    Particles<1> p(3, {});
    p.setCounts(3, 0);
    p.assignGlobalIds(0);
    Kokkos::deep_copy(p.rho, 1.0);
    return p;
}

std::string freshDirectory(const std::string& name) {
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    // One directory per rank count: ctest runs the 1- and 2-rank binaries at the same time.
    const std::filesystem::path dir =
        std::filesystem::path(::testing::TempDir()) / ("sphiros_output_" + name + "_" + std::to_string(ranks));
    if (rank == 0) std::filesystem::remove_all(dir);
    MPI_Barrier(MPI_COMM_WORLD);
    return dir.string();
}

double readScalar(const std::string& path, const char* dataset) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    EXPECT_GE(file, 0) << path;
    const hid_t set   = H5Dopen2(file, dataset, H5P_DEFAULT);
    const hid_t space = H5Dget_space(set);
    std::vector<double> v(H5Sget_simple_extent_npoints(space));
    H5Dread(set, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
    H5Sclose(space);
    H5Dclose(set);
    H5Fclose(file);
    return v.at(0);
}

/// The (name, time) entries of a .series file.
std::vector<std::pair<std::string, double>> readSeries(const std::string& path) {
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    const std::string s = text.str();
    EXPECT_NE(s.find("\"file-series-version\" : \"1.0\""), std::string::npos) << s;
    std::vector<std::pair<std::string, double>> out;
    const std::regex entry(R"re(\{ "name" : "([^"]+)", "time" : ([^ }]+) \})re");
    for (auto it = std::sregex_iterator(s.begin(), s.end(), entry); it != std::sregex_iterator(); ++it)
        out.emplace_back((*it)[1].str(), std::stod((*it)[2].str()));
    return out;
}

sphiros::input::TimeIntegration fixedDt(Real dt, Real end) {
    sphiros::input::TimeIntegration t;
    t.dt       = dt;
    t.end_time = end;
    return t;
}

TEST(OutputObserver, EveryTimeLandsEachFileOnItsTime) {
    const std::string dir = freshDirectory("every_time");
    sphiros::input::OutputConfig config;
    config.prefix     = dir + "/run";
    config.every.time = 0.25;
    config.fields     = {FieldId::rho};
    Particles<1> p = threeParticles();
    sphiros::OutputWriter<1> writer(config, "SI", p, MPI_COMM_WORLD);
    LinearDensity solver;
    sphiros::runTimeLoop<1>(p, solver, fixedDt(0.1, 0.6), {writer.observer()}, MPI_COMM_WORLD);

    const std::vector<std::pair<std::string, double>> expected = {
        {"run_000000.vtkhdf", 0.0}, {"run_000001.vtkhdf", 0.25}, {"run_000002.vtkhdf", 0.5}};
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank != 0) return;
    EXPECT_EQ(readSeries(dir + "/run.vtkhdf.series"), expected);
    for (const auto& [name, t] : expected) {
        const std::string path = dir + "/" + name;
        EXPECT_EQ(readScalar(path, "VTKHDF/FieldData/TimeValue"), t) << name;
        EXPECT_DOUBLE_EQ(readScalar(path, "VTKHDF/PointData/rho"), 1.0 + t) << name;
    }
    EXPECT_FALSE(std::filesystem::exists(dir + "/run_000003.vtkhdf"));
}

TEST(OutputObserver, EveryStepsWritesOnMultiplesOfTheStepCount) {
    const std::string dir = freshDirectory("every_steps");
    sphiros::input::OutputConfig config;
    config.prefix      = dir + "/nested/run";  // the directory is created
    config.every.steps = 2;
    config.fields      = {FieldId::rho, FieldId::v};
    Particles<1> p = threeParticles();
    sphiros::OutputWriter<1> writer(config, "", p, MPI_COMM_WORLD);
    LinearDensity solver;
    sphiros::runTimeLoop<1>(p, solver, fixedDt(0.1, 0.5), {writer.observer()}, MPI_COMM_WORLD);
    // Steps 0..5 at t = 0, 0.1, ..., 0.5: steps 0, 2 and 4 write.
    ASSERT_EQ(writer.files().size(), 3u);
    EXPECT_EQ(writer.files()[1].first, "run_000001.vtkhdf");
    EXPECT_NEAR(writer.files()[1].second, 0.2, 1e-14);
    EXPECT_NEAR(writer.files()[2].second, 0.4, 1e-14);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        EXPECT_EQ(readSeries(dir + "/nested/run.vtkhdf.series").size(), 3u);
    }
}

TEST(OutputObserver, AFieldOfAGroupTheStoreLacksIsAStartUpError) {
    sphiros::input::OutputConfig config;
    config.prefix      = freshDirectory("refused") + "/run";
    config.every.steps = 1;
    config.fields      = {FieldId::grad_v};
    const Particles<1> p = threeParticles();
    EXPECT_THROW(sphiros::OutputWriter<1>(config, "", p, MPI_COMM_WORLD), std::invalid_argument);
}

TEST(OutputObserver, TemperatureAndVoidFractionAreLeftOutWhenNoPartsEOSGivesThem) {
    // The thermo group is allocated only when a Part's EOS knows T and α (particleOptions): without it
    // the two fields are dropped from the files, not written as zeros, and the run goes on.
    sphiros::input::OutputConfig config;
    const std::string dir = freshDirectory("no_thermo");
    config.prefix         = dir + "/run";
    config.every.steps    = 1;
    config.fields         = {FieldId::rho, FieldId::temperature, FieldId::void_fraction};
    const Particles<1> p  = threeParticles();
    ASSERT_FALSE(p.allocated(sphiros::FieldGroup::Thermo));
    sphiros::OutputWriter<1> writer(config, "", p, MPI_COMM_WORLD);
    writer.observer().observe(p, sphiros::Clock{});
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank != 0) return;
    const hid_t file = H5Fopen((dir + "/run_000000.vtkhdf").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    ASSERT_GE(file, 0);
    EXPECT_GT(H5Lexists(file, "/VTKHDF/PointData/rho", H5P_DEFAULT), 0);
    EXPECT_EQ(H5Lexists(file, "/VTKHDF/PointData/temperature", H5P_DEFAULT), 0);
    EXPECT_EQ(H5Lexists(file, "/VTKHDF/PointData/void_fraction", H5P_DEFAULT), 0);
    H5Fclose(file);
}

TEST(OutputObserver, AfterARestartFilesAreNumberedOnAndTheSeriesKeepsTheEarlierOnes) {
    // A run to 0.25, then a restart from its final clock to 0.5 (ticket 13): the same files and series
    // as one run to 0.5. The series also lists a file of a later, abandoned run, which the restart drops.
    const std::string dir = freshDirectory("restart");
    sphiros::input::OutputConfig config;
    config.prefix     = dir + "/run";
    config.every.time = 0.1;
    config.fields     = {FieldId::rho};
    Particles<1> p = threeParticles();
    LinearDensity solver;
    Clock stop;
    {
        sphiros::OutputWriter<1> before(config, "SI", p, MPI_COMM_WORLD);
        stop = sphiros::runTimeLoop<1>(p, solver, fixedDt(0.03, 0.25), {before.observer()}, MPI_COMM_WORLD);
    }
    {
        sphiros::input::OutputConfig abandoned = config;  // a later run from the same files, then given up
        sphiros::OutputWriter<1> later(abandoned, "SI", p, MPI_COMM_WORLD, stop);
        Particles<1> q = threeParticles();
        LinearDensity other;
        Clock c = stop;
        c.time += 0.1;
        sphiros::runTimeLoop<1>(q, other, fixedDt(0.03, 0.4), {later.observer()}, MPI_COMM_WORLD, c);
    }
    sphiros::OutputWriter<1> after(config, "SI", p, MPI_COMM_WORLD, stop);
    sphiros::runTimeLoop<1>(p, solver, fixedDt(0.03, 0.5), {after.observer()}, MPI_COMM_WORLD, stop);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank != 0) return;
    const auto series = readSeries(dir + "/run.vtkhdf.series");
    ASSERT_EQ(series.size(), 6u);
    for (int k = 0; k < 6; ++k) {
        char name[32];
        std::snprintf(name, sizeof name, "run_%06d.vtkhdf", k);
        EXPECT_EQ(series[k].first, name);
        EXPECT_NEAR(series[k].second, 0.1 * k, 1e-12);
        EXPECT_NEAR(readScalar(dir + "/" + name, "VTKHDF/PointData/rho"), 1.0 + 0.1 * k, 1e-12) << name;
    }
}

}  // namespace
