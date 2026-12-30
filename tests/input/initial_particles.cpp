// input::buildParticles: lattice regions and VTKHDF point clouds become Owned
// Particles with the expected count, positions, masses, state, Part ids and global ids.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <limits>
#include <string>

#include "input/initial_particles.hpp"

#ifndef SPHIROS_SOURCE_DIR
#error "SPHIROS_SOURCE_DIR must point at the source tree (tests/input/CMakeLists.txt)"
#endif

namespace {

using sphiros::Particles;
using sphiros::PointCloud;
using sphiros::Real;
using sphiros::input::InputError;
using sphiros::input::parse;
using sphiros::input::parseFile;

template <class V>
auto onHost(const V& view) {
    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
}

TEST(InitialParticles, TheSodLatticeHasTheExpectedCountMassesAndEnergies) {
    const auto in        = parseFile(std::string(SPHIROS_SOURCE_DIR) + "/examples/sod.yaml");
    const Particles<1> p = sphiros::input::buildParticles<1>(in, nullptr);
    // 0.5 / 0.00125 = 400 on the left, 0.5 / 0.01 = 50 on the right.
    ASSERT_EQ(p.n_owned(), 450u);
    EXPECT_EQ(p.n_ghost(), 0u);
    const auto mass = onHost(p.mass);
    const auto eint = onHost(p.eint);
    const auto rho  = onHost(p.rho);
    const auto x    = onHost(p.x);
    const auto v    = onHost(p.v);
    const auto part = onHost(p.part_id);
    const auto gid  = onHost(p.global_id);
    for (std::size_t i = 0; i < 450; ++i) {
        const bool left = i < 400;
        SCOPED_TRACE("i = " + std::to_string(i));
        // Equal masses: 1 × 0.00125 = 0.125 × 0.01.
        EXPECT_NEAR(mass(i), 0.00125, 1e-15);
        // eint as given: p / ((γ − 1) ρ) = 1 / (0.4 × 1) = 2.5 and 0.1 / (0.4 × 0.125) = 2.
        EXPECT_DOUBLE_EQ(eint(i), left ? 2.5 : 2.0);
        EXPECT_DOUBLE_EQ(rho(i), left ? 1.0 : 0.125);
        EXPECT_EQ(part(i), left ? 0 : 1);
        EXPECT_EQ(gid(i), static_cast<std::int64_t>(i));
        EXPECT_EQ(v(i, 0), 0.0);
    }
    // Cell centres.
    EXPECT_DOUBLE_EQ(x(0, 0), 0.000625);
    EXPECT_DOUBLE_EQ(x(399, 0), 0.499375);
    EXPECT_DOUBLE_EQ(x(400, 0), 0.505);
    EXPECT_DOUBLE_EQ(x(449, 0), 0.995);
    // Inviscid allocates no optional group.
    EXPECT_FALSE(p.options().gradient_group);
    EXPECT_FALSE(p.options().evolved_stress_group);
}

const std::string k2D = R"(
simulation:       {name: t, dimension: 2}
eos:              [ {name: gas, type: IdealGas, gamma: 1.4} ]
material_models:  [ {name: inv, type: Inviscid} ]
parts:            [ {name: a, eos: gas, material_model: inv}, {name: b, eos: gas, material_model: inv} ]
particles:
  lattice: [ {part: a, box: [[0, 0], [1, 0.5]], spacing: 0.5, state: {rho: 2.0, eint: 3.0, v: [1.0, -1.0]}} ]
  file:    {path: cloud.vtkhdf, part_field: partId, part_map: {7: {part: b, mass: 0.25}}}
solver:           {kernel: {type: cubic_spline}}
time_integration: {dt: 1.0e-3, end_time: 1.0}
)";

PointCloud twoPointCloud() {
    PointCloud c;
    c.points               = {0.1, 0.2, 0.0, 0.3, 0.4, 0.0};
    c.point_data["partId"] = {1, {7, 7}};
    c.point_data["rho"]    = {1, {1.5, 1.6}};
    c.point_data["eint"]   = {1, {4.0, 5.0}};
    return c;
}

TEST(InitialParticles, A2DLatticeAndAFileCombineLatticeFirst) {
    const auto in = parse(k2D, "t.yaml", "/data");
    EXPECT_EQ(in.file_source->path, "/data/cloud.vtkhdf");
    PointCloud cloud      = twoPointCloud();
    cloud.point_data["v"] = {3, {9.0, 8.0, 0.0, 7.0, 6.0, 0.0}};
    const Particles<2> p  = sphiros::input::buildParticles<2>(in, &cloud);
    ASSERT_EQ(p.n_owned(), 4u);  // 2 × 1 lattice cells, then 2 file Particles
    const auto x    = onHost(p.x);
    const auto v    = onHost(p.v);
    const auto mass = onHost(p.mass);
    const auto rho  = onHost(p.rho);
    const auto eint = onHost(p.eint);
    const auto part = onHost(p.part_id);
    // Lattice, axis 0 fastest; mass = ρ × spacing².
    EXPECT_DOUBLE_EQ(x(0, 0), 0.25);
    EXPECT_DOUBLE_EQ(x(0, 1), 0.25);
    EXPECT_DOUBLE_EQ(x(1, 0), 0.75);
    EXPECT_DOUBLE_EQ(x(1, 1), 0.25);
    EXPECT_DOUBLE_EQ(mass(0), 0.5);
    EXPECT_DOUBLE_EQ(v(1, 0), 1.0);
    EXPECT_DOUBLE_EQ(v(1, 1), -1.0);
    // File: the Part's constant mass, per-Particle rho, eint and v.
    EXPECT_DOUBLE_EQ(x(3, 0), 0.3);
    EXPECT_DOUBLE_EQ(x(3, 1), 0.4);
    EXPECT_DOUBLE_EQ(mass(2), 0.25);
    EXPECT_DOUBLE_EQ(mass(3), 0.25);
    EXPECT_DOUBLE_EQ(rho(3), 1.6);
    EXPECT_DOUBLE_EQ(eint(2), 4.0);
    EXPECT_DOUBLE_EQ(v(3, 0), 7.0);
    EXPECT_DOUBLE_EQ(v(3, 1), 6.0);
    EXPECT_EQ(part(0), 0);
    EXPECT_EQ(part(2), 1);
}

TEST(InitialParticles, FileVelocityDefaultsToZero) {
    const auto in        = parse(k2D, "t.yaml");
    const PointCloud c   = twoPointCloud();
    const Particles<2> p = sphiros::input::buildParticles<2>(in, &c);
    const auto v         = onHost(p.v);
    EXPECT_EQ(v(2, 0), 0.0);
    EXPECT_EQ(v(3, 1), 0.0);
}

std::string errorFor(const PointCloud& c) {
    try {
        (void)sphiros::input::buildParticles<2>(parse(k2D, "t.yaml", "/data"), &c);
    } catch (const InputError& e) {
        return e.what();
    }
    return "<no error>";
}

TEST(InitialParticles, AFileThatDoesNotMatchTheInputIsAnError) {
    PointCloud c = twoPointCloud();
    c.point_data.erase("eint");
    EXPECT_EQ(errorFor(c), "t.yaml: particles.file: /data/cloud.vtkhdf: no point-data array 'eint'");

    c                                = twoPointCloud();
    c.point_data["partId"].values[1] = 3;
    EXPECT_EQ(errorFor(c),
              "t.yaml: particles.file: /data/cloud.vtkhdf: partId = 3 at point 1 has no entry in part_map");

    c                                = twoPointCloud();
    c.point_data["partId"].values[0] = 7.5;
    EXPECT_EQ(errorFor(c),
              "t.yaml: particles.file: /data/cloud.vtkhdf: partId = 7.500000 at point 0 has no entry in part_map");

    c           = twoPointCloud();
    c.points[5] = 0.1;  // z of point 1 in a 2D Simulation
    EXPECT_EQ(errorFor(c),
              "t.yaml: particles.file: /data/cloud.vtkhdf: coordinate 2 at point 1 is not 0 in a 2D simulation");

    c                             = twoPointCloud();
    c.point_data["rho"].values[0] = 0;
    EXPECT_EQ(errorFor(c), "t.yaml: particles.file: /data/cloud.vtkhdf: rho at point 0 is not positive");

    c                              = twoPointCloud();
    c.point_data["eint"].values[1] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(errorFor(c), "t.yaml: particles.file: /data/cloud.vtkhdf: eint at point 1 is not finite");

    c                 = twoPointCloud();
    c.point_data["v"] = {3, {0.0, 0.0, 0.0, 1.0, 2.0, 0.5}};  // out-of-plane velocity in 2D
    EXPECT_EQ(errorFor(c),
              "t.yaml: particles.file: /data/cloud.vtkhdf: v component 2 at point 1 is not 0 in a 2D simulation");

    c                                = twoPointCloud();
    c.point_data["partId"].values[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(errorFor(c),
              "t.yaml: particles.file: /data/cloud.vtkhdf: partId = nan at point 0 has no entry in part_map");

    c                              = twoPointCloud();
    c.point_data["rho"].components = 3;
    c.point_data["rho"].values     = {1, 1, 1, 1, 1, 1};
    EXPECT_EQ(errorFor(c),
              "t.yaml: particles.file: /data/cloud.vtkhdf: point-data array 'rho' has 3 components, expected 1");
}

}  // namespace

TEST(InitialParticles, TemperatureAndVoidFractionAreAllocatedOnlyWhenTheOutputSelectsThem) {
    const std::string base = R"(
simulation:       {name: t, dimension: 1, units: SI}
eos:              [ {name: water, type: WaterPhaseChange} ]
material_models:  [ {name: inv, type: Inviscid} ]
parts:            [ {name: a, eos: water, material_model: inv} ]
particles:
  lattice: [ {part: a, box: [[0], [1]], spacing: 0.5, state: {rho: 1000.0, eint: 8.4e4}} ]
solver:           {kernel: {type: cubic_spline}}
time_integration: {scheme: leapfrog, dt: 1.0e-6, end_time: 1.0e-5}
)";
    // A water EOS alone does not allocate them, nor does the default field list.
    EXPECT_FALSE(sphiros::input::particleOptions(parse(base, "t.yaml")).thermo_group);
    EXPECT_FALSE(sphiros::input::particleOptions(parse(base + "output: {prefix: o, every: {steps: 1}}\n", "t.yaml"))
                     .thermo_group);
    EXPECT_FALSE(sphiros::input::particleOptions(
                     parse(base + "output: {prefix: o, every: {steps: 1}, fields: [rho, p]}\n", "t.yaml"))
                     .thermo_group);
    EXPECT_TRUE(sphiros::input::particleOptions(
                    parse(base + "output: {prefix: o, every: {steps: 1}, fields: [rho, temperature]}\n", "t.yaml"))
                    .thermo_group);
    // Selected, but no Part's EOS knows T and α: nothing to hold, nothing allocated.
    std::string gas = base;
    gas.replace(gas.find("{name: water, type: WaterPhaseChange}"), 37, "{name: water, type: IdealGas, gamma: 1.4}");
    EXPECT_FALSE(sphiros::input::particleOptions(
                     parse(gas + "output: {prefix: o, every: {steps: 1}, fields: [rho, temperature]}\n", "t.yaml"))
                     .thermo_group);
}
