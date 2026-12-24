// Per-point behaviour of each EOS type (spec §4.1). Expected values are worked by hand.
#include <gtest/gtest.h>

#include <array>

#include "eos/ideal_gas.hpp"
#include "eos/stiffened_gas.hpp"

namespace {

using sphiros::IdealGas;
using sphiros::Real;
using sphiros::StiffenedGas;

IdealGas idealGas(Real gamma, Real pcutoff) { return IdealGas(std::array<Real, 2>{gamma, pcutoff}); }
StiffenedGas stiffenedGas(Real gamma, Real pinf, Real pcutoff) {
    return StiffenedGas(std::array<Real, 3>{gamma, pinf, pcutoff});
}

TEST(IdealGas, PressureAndSoundSpeedFollowTheIdealGasLaw) {
    // p = (γ−1)ρu = 0.4 · 2 · 3 = 2.4;  c = √(γp/ρ) = √(1.4 · 2.4 / 2) = √1.68
    const auto pc = idealGas(1.4, 0.0).eval(2.0, 3.0);
    EXPECT_DOUBLE_EQ(pc.p, 2.4);
    EXPECT_DOUBLE_EQ(pc.c, 1.296148139681572);
}

TEST(IdealGas, PressureIsClampedAtPcutoff) {
    const auto pc = idealGas(1.4, 1.0e-6).eval(1.0, 0.0);
    EXPECT_DOUBLE_EQ(pc.p, 1.0e-6);
}

TEST(IdealGas, EnergyFromPressureInvertsEval) {
    const auto eos = idealGas(1.4, 1.0e-6);
    for (Real rho : {0.125, 1.0, 7.5})
        for (Real u : {0.5, 2.5, 1.0e3}) {
            const Real p = eos.eval(rho, u).p;
            EXPECT_NEAR(eos.energyFromPressure(rho, p), u, 1e-12 * u) << "rho " << rho << " u " << u;
        }
}

TEST(StiffenedGas, SoundSpeedIsTheSquareRootNotItsSquare) {
    // Water-like: γ = 4.4, p∞ = 6e8, ρ = 1000, u = 1e6.
    // p = (γ−1)ρu − γp∞ = 3.4e9 − 2.64e9 = 7.6e8;  c = √(γ(p+p∞)/ρ) = √(4.4 · 1.36e9 / 1000) = √5.984e6
    const auto pc = stiffenedGas(4.4, 6.0e8, -1.0e12).eval(1000.0, 1.0e6);
    EXPECT_NEAR(pc.p, 7.6e8, 1e-6);
    EXPECT_NEAR(pc.c, 2446.2215762273054, 1e-9);
}

TEST(StiffenedGas, WithZeroPinfItIsTheIdealGas) {
    const auto stiff = stiffenedGas(1.4, 0.0, 0.0).eval(2.0, 3.0);
    const auto ideal = idealGas(1.4, 0.0).eval(2.0, 3.0);
    EXPECT_DOUBLE_EQ(stiff.p, ideal.p);
    EXPECT_DOUBLE_EQ(stiff.c, ideal.c);
}

TEST(StiffenedGas, EnergyFromPressureInvertsEval) {
    const auto eos = stiffenedGas(4.4, 6.0e8, -1.0e12);
    for (Real rho : {990.0, 1000.0, 1100.0})
        for (Real u : {6.0e5, 1.0e6, 3.0e6}) {
            const Real p = eos.eval(rho, u).p;
            EXPECT_NEAR(eos.energyFromPressure(rho, p), u, 1e-9 * u) << "rho " << rho << " u " << u;
        }
}

TEST(EOSTypes, DeclareTheirInputNameAndParameters) {
    EXPECT_STREQ(IdealGas::name, "IdealGas");
    EXPECT_STREQ(StiffenedGas::name, "StiffenedGas");
    ASSERT_EQ(IdealGas::params.size(), 2u);
    EXPECT_STREQ(IdealGas::params[0].name, "gamma");
    EXPECT_FALSE(IdealGas::params[0].has_default);
    EXPECT_STREQ(IdealGas::params[1].name, "pcutoff");
    EXPECT_TRUE(IdealGas::params[1].has_default);
    EXPECT_EQ(IdealGas::params[1].default_value, 0.0);
    ASSERT_EQ(StiffenedGas::params.size(), 3u);
    EXPECT_STREQ(StiffenedGas::params[1].name, "pinf");
    EXPECT_FALSE(StiffenedGas::params[1].has_default);
}

}  // namespace
