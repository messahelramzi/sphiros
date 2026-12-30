// The Inviscid material model: Euler, σ = −pI, so zero deviatoric stress; and its dispatch
// through the material-model table from inside a kernel.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <array>

#include "material_models/material_model_types.hpp"

// A named namespace: nvcc reports (#177) the members of an anonymous namespace's types that only the
// static_asserts use.
namespace inviscid_test {

using sphiros::Inviscid;
using sphiros::MaterialModelTable;
using sphiros::MaterialState;
using sphiros::Real;
using sphiros::SymTensor;
using sphiros::Tensor;
using sphiros::TypeRef;

static_assert(sphiros::MaterialModelType<Inviscid>);
static_assert(!Inviscid::has_evolved_stress);
static_assert(!Inviscid::has_projection);
static_assert(Inviscid::n_hist == 0);

// Claims evolved stress but defines no deviatoricRateImpl: the concept must reject it.
struct EvolvesWithoutARate : sphiros::MaterialModelBase<EvolvesWithoutARate> {
    static constexpr const char* name = "EvolvesWithoutARate";
    static constexpr std::array<sphiros::Param, 0> params{};
    static constexpr bool has_evolved_stress = true;
    static constexpr bool has_projection     = false;
    static constexpr int n_hist              = 0;
    EvolvesWithoutARate()                    = default;
    explicit EvolvesWithoutARate(const std::array<Real, 0>&) {}
    template <int D>
    KOKKOS_FUNCTION SymTensor<D> deviatoricStressImpl(const MaterialState<D>&, const Tensor<D>&) const {
        return {};
    }
};
// Defines no deviatoricStressImpl at all.
struct NoStress : sphiros::MaterialModelBase<NoStress> {
    static constexpr const char* name = "NoStress";
    static constexpr std::array<sphiros::Param, 0> params{};
    static constexpr bool has_evolved_stress = false;
    static constexpr bool has_projection     = false;
    static constexpr int n_hist              = 0;
    NoStress()                               = default;
    explicit NoStress(const std::array<Real, 0>&) {}
};
static_assert(!sphiros::MaterialModelType<EvolvesWithoutARate>);
static_assert(!sphiros::MaterialModelType<NoStress>);

template <int D>
struct Dim {
    static constexpr int value = D;
};
template <class T>
class InviscidModel : public ::testing::Test {
   protected:
    static constexpr int D = T::value;
};
using Dimensions = ::testing::Types<Dim<1>, Dim<2>, Dim<3>>;
TYPED_TEST_SUITE(InviscidModel, Dimensions);

template <int D>
Tensor<D> shearingGradient() {
    Tensor<D> grad_v{};
    for (int a = 0; a < D; ++a)
        for (int b = 0; b < D; ++b) grad_v[a * D + b] = 1.0 + a - 2.0 * b;  // non-zero, not symmetric
    return grad_v;
}

TYPED_TEST(InviscidModel, HasNoDeviatoricStressWhateverTheVelocityGradient) {
    constexpr int D = TestFixture::D;
    const Inviscid model(std::array<Real, 0>{});
    MaterialState<D> state{};
    state.rho = 1.0;
    state.p   = 2.5;
    for (int k = 0; k < sphiros::NSym(D); ++k) state.s[k] = 3.0 + k;  // ignored by Inviscid

    const SymTensor<D> s = model.deviatoricStress(state, shearingGradient<D>());
    for (int k = 0; k < sphiros::NSym(D); ++k) EXPECT_EQ(s[k], 0.0) << "component " << k;
}

TEST(Inviscid, EffectiveSoundSpeedIsTheEOSSoundSpeed) {
    const Inviscid model(std::array<Real, 0>{});
    EXPECT_EQ(model.effectiveSoundSpeed(340.0, 1.2), 340.0);
    EXPECT_STREQ(Inviscid::name, "Inviscid");
    EXPECT_EQ(Inviscid::params.size(), 0u);
}

// Stage 7 shape: per Particle, select the Part's model through the table and write σ_dev.
template <int D>
void deviatoricStressStage(const MaterialModelTable& table, TypeRef ref, const Kokkos::View<Real* [D][D]>& grad_v,
                           const Kokkos::View<Real * [sphiros::NSym(D)]>& sigma_dev) {
    Kokkos::parallel_for(
        "test::deviatoricStressStage", grad_v.extent(0), KOKKOS_LAMBDA(const int i) {
            Tensor<D> g;
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b) g[a * D + b] = grad_v(i, a, b);
            MaterialState<D> state{};
            state.rho            = 1.0;
            const SymTensor<D> s = sphiros::deviatoricStress(table, ref, state, g);
            for (int k = 0; k < sphiros::NSym(D); ++k) sigma_dev(i, k) = s[k];
        });
}

TYPED_TEST(InviscidModel, DispatchedFromAKernelThroughTheMaterialTable) {
    constexpr int D = TestFixture::D;
    MaterialModelTable table;
    const TypeRef ref = table.add(Inviscid(std::array<Real, 0>{}));

    const int n = 8;
    Kokkos::View<Real* [D][D]> grad_v("grad_v", n);
    Kokkos::View<Real * [sphiros::NSym(D)]> sigma_dev("sigma_dev", n);
    Kokkos::deep_copy(grad_v, 4.0);
    Kokkos::deep_copy(sigma_dev, -1.0);

    deviatoricStressStage<D>(table, ref, grad_v, sigma_dev);

    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, sigma_dev);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < sphiros::NSym(D); ++k) EXPECT_EQ(h(i, k), 0.0) << "particle " << i;
}

}  // namespace inviscid_test
