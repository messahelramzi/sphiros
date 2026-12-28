// The Newtonian viscous fluid (ticket 19): τ = 2μ(D − ⅓tr(D)I) with D the symmetric part of ∇v, the
// kinematic viscosity μ/ρ for the viscous time step, and dispatch through the material-model table.
// Expected values are worked by hand from the formula (non-symmetric ∇v with a non-zero trace).
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <array>

#include "material_models/material_model_types.hpp"

namespace {

using sphiros::Inviscid;
using sphiros::MaterialModelTable;
using sphiros::MaterialState;
using sphiros::Newtonian;
using sphiros::Real;
using sphiros::SymTensor;
using sphiros::Tensor;
using sphiros::TypeRef;

static_assert(sphiros::MaterialModelType<Newtonian>);
static_assert(!Newtonian::has_evolved_stress);
static_assert(!Newtonian::has_projection);
static_assert(Newtonian::n_hist == 0);

constexpr Real kTol = 1e-14;

TEST(Newtonian, DeclaresItsInputKeys) {
    EXPECT_STREQ(Newtonian::name, "Newtonian");
    ASSERT_EQ(Newtonian::params.size(), 1u);
    EXPECT_STREQ(Newtonian::params[0].name, "mu");
    EXPECT_FALSE(Newtonian::params[0].has_default);
}

TEST(Newtonian, StressIn1DKeepsTheThirdOfTheTrace) {
    const Newtonian model(std::array<Real, 1>{1.5});
    MaterialState<1> state{};
    state.rho = 2.0;
    const SymTensor<1> tau = model.deviatoricStress<1>(state, Tensor<1>{3.0});
    EXPECT_NEAR(tau[0], 6.0, kTol);  // D = 3, D − ⅓trD = 2, τ = 2 · 1.5 · 2
}

TEST(Newtonian, StressIn2DIsTwiceMuTimesTheDeviatoricStrainRate) {
    const Newtonian model(std::array<Real, 1>{0.5});
    MaterialState<2> state{};
    state.rho = 1.0;
    state.p   = 7.0;  // the pressure does not enter τ
    // ∇v = [[1, 2], [0, −3]]: D = [[1, 1], [1, −3]], trD = −2.
    const SymTensor<2> tau = model.deviatoricStress<2>(state, Tensor<2>{1.0, 2.0, 0.0, -3.0});
    EXPECT_NEAR(tau[0], 5.0 / 3.0, kTol);   // xx
    EXPECT_NEAR(tau[1], -7.0 / 3.0, kTol);  // yy
    EXPECT_NEAR(tau[2], 1.0, kTol);         // xy
}

TEST(Newtonian, StressIn3DIsTwiceMuTimesTheDeviatoricStrainRate) {
    const Newtonian model(std::array<Real, 1>{2.0});
    MaterialState<3> state{};
    state.rho = 1.0;
    // ∇v = [[1, 2, 3], [4, 5, 6], [7, 8, 10]]: trD = 16, D_xy = 3, D_xz = 5, D_yz = 7; 2μ = 4.
    // Deviator diagonal: 1 − 16/3 = −13/3, 5 − 16/3 = −1/3, 10 − 16/3 = 14/3.
    const SymTensor<3> tau =
        model.deviatoricStress<3>(state, Tensor<3>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0});
    EXPECT_NEAR(tau[0], -52.0 / 3.0, kTol);  // xx
    EXPECT_NEAR(tau[1], -4.0 / 3.0, kTol);   // yy
    EXPECT_NEAR(tau[2], 56.0 / 3.0, kTol);   // zz
    EXPECT_NEAR(tau[3], 12.0, kTol);         // xy
    EXPECT_NEAR(tau[4], 20.0, kTol);         // xz
    EXPECT_NEAR(tau[5], 28.0, kTol);         // yz
}

TEST(Newtonian, RigidRotationAndExpansionFreeShearOnly) {
    const Newtonian model(std::array<Real, 1>{3.0});
    MaterialState<2> state{};
    state.rho = 1.0;
    // A rigid rotation (antisymmetric ∇v) has no strain rate: no stress.
    const SymTensor<2> rotation = model.deviatoricStress<2>(state, Tensor<2>{0.0, -4.0, 4.0, 0.0});
    for (int k = 0; k < 3; ++k) EXPECT_NEAR(rotation[k], 0.0, kTol) << "component " << k;
}

TEST(Newtonian, KinematicViscosityIsMuOverRho) {
    const Newtonian model(std::array<Real, 1>{1.0e-3});
    EXPECT_NEAR(model.kinematicViscosity(1000.0), 1.0e-6, 1e-20);
    const Inviscid inviscid(std::array<Real, 0>{});
    EXPECT_EQ(inviscid.kinematicViscosity(1000.0), 0.0);
}

TEST(Newtonian, EffectiveSoundSpeedIsTheEOSSoundSpeed) {
    const Newtonian model(std::array<Real, 1>{1.0});
    EXPECT_EQ(model.effectiveSoundSpeed(340.0, 1.2), 340.0);
}

// A free function: nvcc refuses an extended lambda in a test body (a private member function).
void dispatchBoth(const MaterialModelTable& table, const TypeRef inviscid, const TypeRef newtonian,
                  const Kokkos::View<Real* [3]>& tau, const Kokkos::View<Real*>& nu) {
    Kokkos::parallel_for(
        "test::newtonian_dispatch", 2, KOKKOS_LAMBDA(const int i) {
            const TypeRef ref = i == 0 ? inviscid : newtonian;
            MaterialState<2> state{};
            state.rho              = 4.0;
            const SymTensor<2> s   = sphiros::deviatoricStress<2>(table, ref, state, Tensor<2>{1.0, 2.0, 0.0, -3.0});
            for (int k = 0; k < 3; ++k) tau(i, k) = s[k];
            nu(i) = sphiros::kinematicViscosity(table, ref, state.rho);
        });
}

TEST(Newtonian, DispatchedFromAKernelNextToInviscid) {
    MaterialModelTable table;
    const TypeRef inviscid  = table.add(Inviscid(std::array<Real, 0>{}));
    const TypeRef newtonian = table.add(Newtonian(std::array<Real, 1>{0.5}));

    Kokkos::View<Real* [3]> tau("tau", 2);
    Kokkos::View<Real*> nu("nu", 2);
    dispatchBoth(table, inviscid, newtonian, tau, nu);
    auto t = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, tau);
    auto n = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, nu);
    for (int k = 0; k < 3; ++k) EXPECT_EQ(t(0, k), 0.0);
    EXPECT_NEAR(t(1, 0), 5.0 / 3.0, kTol);
    EXPECT_NEAR(t(1, 1), -7.0 / 3.0, kTol);
    EXPECT_NEAR(t(1, 2), 1.0, kTol);
    EXPECT_EQ(n(0), 0.0);
    EXPECT_NEAR(n(1), 0.125, kTol);
}

}  // namespace
