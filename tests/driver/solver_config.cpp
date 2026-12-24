// The driver's conversion from SimulationInput to the Spatial solver's config (build ticket 08).
#include <gtest/gtest.h>

#include <string>

#include "driver/solver_config.hpp"
#include "input/simulation_input.hpp"

namespace {

using sphiros::MirrorType;

TEST(SolverConfig, CarriesPartsEtaDissipationAndMirrorPlanes) {
    const auto in = sphiros::input::parseFile(std::string(SPHIROS_SOURCE_DIR) + "/examples/sod.yaml");
    ASSERT_EQ(in.parts.size(), 2u);
    const auto cfg = sphiros::spatialSolverConfig<1>(in);
    ASSERT_EQ(cfg.part_eos.size(), 2u);
    ASSERT_EQ(cfg.part_material_model.size(), 2u);
    for (std::size_t k = 0; k < 2; ++k) {
        EXPECT_EQ(cfg.part_eos[k].tag, in.parts[k].eos.tag);
        EXPECT_EQ(cfg.part_eos[k].slot, in.parts[k].eos.slot);
        EXPECT_EQ(cfg.part_material_model[k].tag, in.parts[k].material_model.tag);
    }
    EXPECT_EQ(cfg.eta, in.solver.eta);
    EXPECT_EQ(cfg.dissipation.alpha_v, in.solver.dissipation.alpha_v);
    // sod.yaml: planes at x = 0 (normal −1) and x = 1 (normal +1), both slip.
    ASSERT_EQ(cfg.mirror_planes.size(), 2u);
    EXPECT_EQ(cfg.mirror_planes[0].point[0], 0.0);
    EXPECT_EQ(cfg.mirror_planes[0].normal[0], -1.0);
    EXPECT_EQ(cfg.mirror_planes[1].point[0], 1.0);
    EXPECT_EQ(cfg.mirror_planes[1].normal[0], 1.0);
    EXPECT_EQ(cfg.mirror_planes[1].type, MirrorType::slip);
}

TEST(SolverConfig, RejectsADimensionThatDoesNotMatchTheInput) {
    const auto in = sphiros::input::parseFile(std::string(SPHIROS_SOURCE_DIR) + "/examples/sod.yaml");
    EXPECT_THROW(sphiros::spatialSolverConfig<2>(in), std::invalid_argument);
}

}  // namespace
