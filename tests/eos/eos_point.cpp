// Per-point behaviour of each EOS type. Expected values are worked by hand for the ideal and
// stiffened gases; for the others they are printed by tests/validation/eos_models.py, whose sound speed
// comes from the thermodynamic identity by complex-step derivatives, not from the formulas tested here.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <initializer_list>
#include <utility>

#include "eos/ideal_gas.hpp"
#include "eos/jwl.hpp"
#include "eos/jwl_isentropic.hpp"
#include "eos/mie_gruneisen.hpp"
#include "eos/stiffened_gas.hpp"
#include "eos/tait.hpp"

namespace {

using sphiros::IdealGas;
using sphiros::JWL;
using sphiros::JWLIsentropic;
using sphiros::MieGruneisen;
using sphiros::Real;
using sphiros::StiffenedGas;
using sphiros::Tait;

// c² = ∂p/∂ρ|_eint + (p/ρ²) ∂p/∂eint|_ρ, the derivatives by central differences of eval's p.
template <class EOS>
void expectThermodynamicallyConsistent(const EOS& eos, std::initializer_list<std::pair<Real, Real>> states) {
    for (const auto& [rho, eint] : states) {
        const Real hr = 1e-6 * rho, hu = 1e-6 * std::max(std::abs(eint), Real(1));
        const Real dp_drho = (eos.eval(rho + hr, eint).p - eos.eval(rho - hr, eint).p) / (2 * hr);
        const Real dp_du   = (eos.eval(rho, eint + hu).p - eos.eval(rho, eint - hu).p) / (2 * hu);
        const auto pc      = eos.eval(rho, eint);
        EXPECT_NEAR(pc.c * pc.c, dp_drho + pc.p / (rho * rho) * dp_du, 1e-6 * pc.c * pc.c)
            << "rho " << rho << " eint " << eint;
    }
}

// Expects p and c at (rho, eint) to match the reference model's values.
template <class EOS>
void expectReference(const EOS& eos, Real rho, Real eint, Real p, Real c) {
    const auto pc = eos.eval(rho, eint);
    EXPECT_NEAR(pc.p, p, 1e-12 * std::abs(p)) << "rho " << rho << " eint " << eint;
    EXPECT_NEAR(pc.c, c, 1e-10 * c) << "rho " << rho << " eint " << eint;
}

// Water in g/cm³ and dyn/cm², the reference Fortran code's case 05 (eos_models.WATER_TAIT_CGS).
Tait taitWater() { return Tait(std::array<Real, 5>{1.0, 3.31e9, 7.15, 1.0e6, 220.2726}); }

IdealGas idealGas(Real gamma, Real pcutoff) { return IdealGas(std::array<Real, 2>{gamma, pcutoff}); }
StiffenedGas stiffenedGas(Real gamma, Real pinf, Real pcutoff) {
    return StiffenedGas(std::array<Real, 3>{gamma, pinf, pcutoff});
}

TEST(IdealGas, PressureAndSoundSpeedFollowTheIdealGasLaw) {
    // p = (γ−1)ρ eint = 0.4 · 2 · 3 = 2.4;  c = √(γp/ρ) = √(1.4 · 2.4 / 2) = √1.68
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
        for (Real eint : {0.5, 2.5, 1.0e3}) {
            const Real p = eos.eval(rho, eint).p;
            EXPECT_NEAR(eos.energyFromPressure(rho, p, -1.0), eint, 1e-12 * eint) << "rho " << rho << " eint " << eint;
        }
}

TEST(StiffenedGas, SoundSpeedIsTheSquareRootNotItsSquare) {
    // Water-like: γ = 4.4, p∞ = 6e8, ρ = 1000, eint = 1e6.
    // p = (γ−1)ρ eint − γp∞ = 3.4e9 − 2.64e9 = 7.6e8;  c = √(γ(p+p∞)/ρ) = √(4.4 · 1.36e9 / 1000) = √5.984e6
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
        for (Real eint : {6.0e5, 1.0e6, 3.0e6}) {
            const Real p = eos.eval(rho, eint).p;
            EXPECT_NEAR(eos.energyFromPressure(rho, p, -1.0), eint, 1e-9 * eint) << "rho " << rho << " eint " << eint;
        }
}

TEST(Tait, PressureAndSoundSpeedMatchTheReferenceModel) {
    const auto eos = taitWater();
    expectReference(eos, 1.0, 0.0, 1000000.0, 153839.2017659998);    // p = A at ρ₀
    expectReference(eos, 1.05, 0.0, 1382713479.6125245, 178740.97081219315);
}

TEST(Tait, PressureIsClampedAtPcutoffButTheSoundSpeedIsNot) {
    expectReference(taitWater(), 0.98, 0.0, 220.2726, 144573.00249227928);
}

TEST(Tait, IsBarotropicSoTheEnergyIsKept) {
    const auto eos = taitWater();
    EXPECT_EQ(eos.eval(1.05, 0.0).p, eos.eval(1.05, 7.0e9).p);
    EXPECT_EQ(eos.energyFromPressure(1.05, 2.0e9, 3.5e9), 3.5e9);
}

TEST(Tait, SoundSpeedIsThermodynamicallyConsistent) {
    expectThermodynamicallyConsistent(taitWater(), {{1.0, 0.0}, {1.05, 1.0e9}, {1.3, 0.0}});
}

// TNT in g/cm³ and dyn/cm², the reference Fortran code's case 05 (eos_models.TNT_CGS); v_cj 1 is no burn fraction.
JWL tnt(Real v_cj = 1.0) { return JWL(std::array<Real, 7>{1.63, 5.484e12, 9.375e10, 4.94, 1.21, 0.28, v_cj}); }

TEST(JWL, PressureAndSoundSpeedMatchTheReferenceModel) {
    expectReference(tnt(), 1.63, 4.2181595e10, 77750444034.53264, 384649.2631306668);  // case 05's explosive
    expectReference(tnt(), 0.8, 2.0e10, 11768559239.523125, 182195.91557706957);
    expectReference(tnt(), 2.0, 5.0e10, 144090510587.30316, 470574.38257846463);
}

TEST(JWL, TheBurnFractionScalesThePressureUpToFullBurnAtTheCJVolume) {
    // F = (1 − ρ₀/ρ)/(1 − V_CJ): 0.6417 at ρ = 1.9, clamped to 1 at ρ = 2.5 (V = 0.652 < V_CJ = 0.74).
    expectReference(tnt(0.74), 1.9, 4.0e10, 65294228498.221695, 558698.997593257);
    expectReference(tnt(0.74), 2.5, 4.0e10, 255366091963.3288, 540684.9667968234);
    EXPECT_DOUBLE_EQ(tnt(0.74).eval(2.5, 4.0e10).p, tnt().eval(2.5, 4.0e10).p);
}

TEST(JWL, UnburnedExplosiveHasNoPressureAndKeepsItsEnergy) {
    const auto eos = tnt(0.74);
    for (Real rho : {1.2, 1.63}) {  // V >= 1: F = 0
        EXPECT_EQ(eos.eval(rho, 4.0e10).p, 0.0) << rho;
        EXPECT_EQ(eos.energyFromPressure(rho, 0.0, 4.0e10), 4.0e10) << rho;
    }
}

TEST(JWL, EnergyFromPressureInvertsEval) {
    // With the burn fraction, at densities where F > 0 (partly and fully burnt).
    for (const auto& [eos, rhos] : {std::pair{tnt(), std::array<Real, 3>{0.8, 1.63, 2.5}},
                                    std::pair{tnt(0.74), std::array<Real, 3>{1.7, 1.9, 2.5}}})
        for (Real rho : rhos)
            for (Real eint : {1.0e10, 4.2e10}) {
                const Real p = eos.eval(rho, eint).p;
                EXPECT_NEAR(eos.energyFromPressure(rho, p, -1.0), eint, 1e-9 * eint)
                    << "rho " << rho << " eint " << eint;
            }
}

TEST(JWL, SoundSpeedIsThermodynamicallyConsistent) {
    expectThermodynamicallyConsistent(tnt(), {{0.5, 1.0e10}, {1.63, 4.2e10}, {2.4, 6.0e10}});
    expectThermodynamicallyConsistent(tnt(0.74), {{1.8, 4.0e10}, {2.1, 1.0e10}, {2.6, 4.0e10}});
}

// PBX 9501 along its CJ isentrope in g/cm³ and Mbar (eos_models.PBX9501_ISENTROPE).
JWLIsentropic pbx9501(Real v_cj = 1.0) {
    return JWLIsentropic(std::array<Real, 8>{1.84, 8.545, 0.20493, 0.00754, 4.6, 1.35, 0.25, v_cj});
}

TEST(JWLIsentropic, PressureAndSoundSpeedMatchTheReferenceModel) {
    expectReference(pbx9501(), 1.84, 0.0, 0.14655904305205653, 0.5087563435901015);
    expectReference(pbx9501(), 2.4, 0.0, 0.3345533944929504, 0.6372287811874533);
    expectReference(pbx9501(), 1.2, 0.0, 0.03766561273397602, 0.3043542649150592);
    expectReference(pbx9501(0.7403311), 2.1, 0.0, 0.1065618206550285, 0.7193182259524049);  // F = 0.48
}

TEST(JWLIsentropic, IsBarotropicSoTheEnergyIsKept) {
    const auto eos = pbx9501();
    EXPECT_EQ(eos.eval(2.0, 0.0).p, eos.eval(2.0, 0.5).p);
    EXPECT_EQ(eos.energyFromPressure(2.0, 0.3, 0.25), 0.25);
}

TEST(JWLIsentropic, SoundSpeedIsThermodynamicallyConsistent) {
    expectThermodynamicallyConsistent(pbx9501(), {{1.0, 0.0}, {1.84, 0.0}, {2.6, 0.0}});
    expectThermodynamicallyConsistent(pbx9501(0.7403311), {{2.1, 0.0}, {2.6, 0.0}});
}

// Water in g/cm³, cm/µs and Mbar, the reference Fortran code's case 06 (eos_models.WATER_GRUNEISEN_MBAR).
MieGruneisen gruneisenWater() { return MieGruneisen(std::array<Real, 7>{1.0, 0.1484, 0.11, 1.979, 0.0, 0.0, 3.0}); }

TEST(MieGruneisen, PressureAndSoundSpeedMatchTheReferenceModel) {
    const auto water = gruneisenWater();
    expectReference(water, 1.2, 0.01, 0.01478888918851236, 0.3111366849914767);      // compression
    expectReference(water, 0.9, 0.01, -0.0041022559999999994, 0.23018431219404792);  // tension
    expectReference(water, 1.0, 0.02, 0.0022, 0.2868179910675061);                   // μ = 0
    // Every Hugoniot term: S₂, S₃ and a (aluminium-like, made up).
    const MieGruneisen full(std::array<Real, 7>{2.7, 0.53, 1.97, 1.5, 0.3, 0.1, 0.48});
    expectReference(full, 3.0, 0.05, 0.3681952478495993, 0.7777172070554055);
}

TEST(MieGruneisen, PressureAndSoundSpeedAreContinuousBetweenTensionAndCompression) {
    const MieGruneisen full(std::array<Real, 7>{2.7, 0.53, 1.97, 1.5, 0.3, 0.1, 0.48});
    for (const auto& eos : {gruneisenWater(), full}) {
        const Real rho0 = eos.rho0, eps = 1e-9;
        const auto below = eos.eval(rho0 * (1 - eps), 0.01), above = eos.eval(rho0 * (1 + eps), 0.01);
        EXPECT_NEAR(below.p, above.p, 1e-7 * std::abs(below.p) + 1e-12);
        EXPECT_NEAR(below.c, above.c, 1e-7 * below.c);
    }
}

TEST(MieGruneisen, EnergyFromPressureInvertsEval) {
    const auto eos = gruneisenWater();
    for (Real rho : {0.995, 1.0, 1.2, 1.6})
        for (Real eint : {0.001, 0.02}) {
            const Real p = eos.eval(rho, eint).p;
            EXPECT_NEAR(eos.energyFromPressure(rho, p, -1.0), eint, 1e-9 * eint) << "rho " << rho << " eint " << eint;
        }
}

TEST(MieGruneisen, SoundSpeedIsThermodynamicallyConsistent) {
    expectThermodynamicallyConsistent(gruneisenWater(), {{0.97, 0.01}, {1.1, 0.0}, {1.5, 0.05}});
    const MieGruneisen full(std::array<Real, 7>{2.7, 0.53, 1.97, 1.5, 0.3, 0.1, 0.48});
    expectThermodynamicallyConsistent(full, {{2.5, 0.05}, {3.0, 0.05}, {3.6, 0.1}});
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
