// Behaviour of the Particles<D> store (spec §3, ADR 0003), for D = 1, 2, 3.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <Kokkos_Core.hpp>

#include "particles/particles.hpp"

namespace {

using sphiros::ParticleOptions;
using sphiros::Particles;
using sphiros::Real;

template <int D>
struct Dim {
    static constexpr int value = D;
};

template <class T>
class ParticlesStore : public ::testing::Test {
   protected:
    static constexpr int D = T::value;
};

using Dimensions = ::testing::Types<Dim<1>, Dim<2>, Dim<3>>;
TYPED_TEST_SUITE(ParticlesStore, Dimensions);

// A known value for Particle i, component k of field f: distinct across Particles, components and fields.
Real tag(int field, std::size_t i, std::size_t k = 0) { return 1000.0 * field + 10.0 * double(i) + double(k); }

// Calls g(component, element) for every component of row i of a host View of rank 1, 2 or 3.
template <class H, class G>
void forRow(const H& h, std::size_t i, G&& g) {
    if constexpr (H::rank == 1) {
        g(0, h(i));
    } else if constexpr (H::rank == 2) {
        for (std::size_t k = 0; k < h.extent(1); ++k) g(k, h(i, k));
    } else {
        for (std::size_t a = 0; a < h.extent(1); ++a)
            for (std::size_t b = 0; b < h.extent(2); ++b) g(a * h.extent(2) + b, h(i, a, b));
    }
}

// Writes tag(field, i, k) into every component of rows [0, n) of every allocated field.
template <int D>
void tagEveryField(Particles<D>& particles, std::size_t n) {
    particles.forEachField([&](const sphiros::FieldDescriptor& field, auto& view) {
        if (!view.is_allocated()) return;
        auto h = Kokkos::create_mirror_view(view);
        for (std::size_t i = 0; i < n; ++i)
            forRow(h, i, [&](std::size_t k, auto& e) {
                e = static_cast<std::remove_reference_t<decltype(e)>>(tag(int(field.id), i, k));
            });
        Kokkos::deep_copy(view, h);
    });
}

// Expects row i of every allocated field to hold the tags of Particle source(i). Returns the fields checked.
template <int D, class Source>
int expectEveryFieldFrom(const Particles<D>& particles, std::size_t n, Source source) {
    int checked = 0;
    particles.forEachField([&](const sphiros::FieldDescriptor& field, const auto& view) {
        if (!view.is_allocated()) return;
        ++checked;
        auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
        for (std::size_t i = 0; i < n; ++i)
            forRow(h, i, [&](std::size_t k, const auto& e) {
                EXPECT_EQ(double(e), tag(int(field.id), source(i), k))
                    << field.name << " slot " << i << " component " << k;
            });
    });
    return checked;
}

ParticleOptions everyGroup() {
    ParticleOptions all;
    all.gradient_group       = true;
    all.evolved_stress_group = true;
    all.thermo_group         = true;
    all.n_hist_max           = 2;
    return all;
}

TYPED_TEST(ParticlesStore, GrowingCapacityKeepsEveryFieldOfEveryParticle) {
    constexpr int D = TestFixture::D;
    const std::size_t n = 4;
    Particles<D> particles(n, everyGroup());
    particles.setCounts(n, 0);
    tagEveryField(particles, n);

    particles.ensureCapacity(n + 1);

    EXPECT_GE(particles.capacity(), n + 1);
    EXPECT_EQ(particles.n_owned(), n);
    particles.forEachField([&](const sphiros::FieldDescriptor& field, const auto& view) {
        EXPECT_EQ(view.extent(0), particles.capacity()) << field.name;
    });
    EXPECT_EQ(particles.history.extent(1), 2u);
    EXPECT_EQ(expectEveryFieldFrom(particles, n, [](std::size_t i) { return i; }), int(sphiros::kFieldCount));
}

TYPED_TEST(ParticlesStore, PermutationMovesEachParticlesFieldsTogether) {
    constexpr int D = TestFixture::D;
    const std::size_t n = 4;
    Particles<D> particles(n + 2, everyGroup());
    particles.setCounts(n, 2);  // two ghost slots, left untouched
    tagEveryField(particles, n + 2);

    const int order[] = {2, 0, 3, 1};  // slot i receives the Particle from slot order[i]
    Kokkos::View<int*> perm("perm", n);
    auto perm_h = Kokkos::create_mirror_view(perm);
    for (std::size_t i = 0; i < n; ++i) perm_h(i) = order[i];
    Kokkos::deep_copy(perm, perm_h);

    particles.permute(perm);

    EXPECT_EQ(expectEveryFieldFrom(particles, n + 2,
                                   [&](std::size_t i) { return i < n ? std::size_t(order[i]) : i; }),
              int(sphiros::kFieldCount));
}

TYPED_TEST(ParticlesStore, GrowsByTheGrowthFactorOrToTheRequestWhicheverIsLarger) {
    constexpr int D = TestFixture::D;
    Particles<D> particles(8, ParticleOptions{});
    particles.ensureCapacity(9);
    EXPECT_EQ(particles.capacity(), 10u);  // 1.25 × 8
    particles.ensureCapacity(100);
    EXPECT_EQ(particles.capacity(), 100u);
    particles.ensureCapacity(50);  // never shrinks
    EXPECT_EQ(particles.capacity(), 100u);
}

// Spec §3 field classes, in descriptor order. Written out here, not read from the code.
const std::vector<std::string> kSpecFieldNames = {
    // constant
    "mass", "part_id", "global_id",
    // evolved state (s, history: evolved-stress group)
    "x", "v", "rho", "u", "s", "history",
    // leapfrog cross-step (s_half: evolved-stress group)
    "rho_half", "u_half", "v_half", "s_half",
    // derived per step (grad_v, sigma_dev: gradient group; temperature, void_fraction: thermo group,
    // filled only for output)
    "h", "p", "c", "omega", "grad_v", "sigma_dev", "temperature", "void_fraction",
    // rates, kept across steps as Liu's previous rates (dsdt: evolved-stress group)
    "dvdt", "drhodt", "dudt", "dsdt"};

// Component count per Particle that spec §3 gives each field shape, NSym(D) = 1, 3, 6.
std::size_t specComponents(sphiros::FieldKind kind, int D, int n_hist_max) {
    using sphiros::FieldKind;
    const int nsym[] = {0, 1, 3, 6};
    switch (kind) {
        case FieldKind::Vector: return D;
        case FieldKind::SymTensor: return nsym[D];
        case FieldKind::Tensor: return D * D;
        case FieldKind::History: return n_hist_max;
        default: return 1;
    }
}

TYPED_TEST(ParticlesStore, VisitsEveryFieldOnceInDescriptorOrderWithAMatchingView) {
    constexpr int D = TestFixture::D;
    const ParticleOptions all = everyGroup();
    Particles<D> particles(5, all);

    std::vector<std::string> visited;
    particles.forEachField([&](const sphiros::FieldDescriptor& field, const auto& view) {
        visited.emplace_back(field.name);
        EXPECT_EQ(view.label(), field.name);
        ASSERT_EQ(view.extent(0), 5u) << field.name;
        std::size_t components = 1;
        for (std::size_t r = 1; r < view.rank(); ++r) components *= view.extent(r);
        EXPECT_EQ(components, specComponents(field.kind, D, all.n_hist_max)) << field.name;
    });
    EXPECT_EQ(visited, kSpecFieldNames);
    EXPECT_EQ(sphiros::kFieldDescriptors.size(), kSpecFieldNames.size());
}

TYPED_TEST(ParticlesStore, GlobalIdsAreTheRankOffsetPlusTheLocalIndex) {
    constexpr int D = TestFixture::D;
    Particles<D> particles(5, ParticleOptions{});
    particles.setCounts(3, 2);
    Kokkos::deep_copy(particles.global_id, -1);

    particles.assignGlobalIds(std::int64_t{1} << 40);  // beyond int32: ids are int64

    auto gid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, particles.global_id);
    EXPECT_EQ(gid(0), 1099511627776);
    EXPECT_EQ(gid(1), 1099511627777);
    EXPECT_EQ(gid(2), 1099511627778);
    EXPECT_EQ(gid(3), -1);  // ghost slots get their ids from the halo, not here
    EXPECT_EQ(gid(4), -1);
}

TYPED_TEST(ParticlesStore, RejectsCountsBeyondCapacityAndAPermutationOfTheWrongLength) {
    constexpr int D = TestFixture::D;
    Particles<D> particles(4, ParticleOptions{});
    EXPECT_THROW(particles.setCounts(3, 2), std::length_error);
    particles.setCounts(3, 1);
    EXPECT_EQ(particles.size(), 4u);
    EXPECT_EQ(particles.n_ghost(), 1u);
    Kokkos::View<int*> perm("perm", 4);
    EXPECT_THROW(particles.permute(perm), std::invalid_argument);
}

// The fields spec §3 puts in each optional group. Written out here, not read from the code.
const std::vector<std::string> kGradientGroup      = {"grad_v", "sigma_dev"};
const std::vector<std::string> kEvolvedStressGroup = {"s", "history", "s_half", "dsdt"};
const std::vector<std::string> kThermoGroup         = {"temperature", "void_fraction"};

template <int D>
std::vector<std::string> allocatedFields(const Particles<D>& particles) {
    std::vector<std::string> names;
    particles.forEachField([&](const sphiros::FieldDescriptor& field, const auto& view) {
        if (view.is_allocated()) names.emplace_back(field.name);
    });
    return names;
}

bool contains(const std::vector<std::string>& names, const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}

TYPED_TEST(ParticlesStore, PureEulerRunAllocatesNeitherOptionalGroupEvenAfterGrowthAndPermutation) {
    constexpr int D = TestFixture::D;
    Particles<D> particles(3, ParticleOptions{});
    particles.setCounts(3, 0);
    particles.ensureCapacity(10);
    Kokkos::View<int*> perm("perm", 3);
    Kokkos::deep_copy(perm, 0);  // any index array of length n_owned exercises the permute path
    particles.permute(perm);

    const auto names = allocatedFields(particles);
    for (const auto& name : kGradientGroup) EXPECT_FALSE(contains(names, name)) << name;
    for (const auto& name : kEvolvedStressGroup) EXPECT_FALSE(contains(names, name)) << name;
    for (const auto& name : kThermoGroup) EXPECT_FALSE(contains(names, name)) << name;
    EXPECT_EQ(names.size(),
              kSpecFieldNames.size() - kGradientGroup.size() - kEvolvedStressGroup.size() - kThermoGroup.size());
}

TYPED_TEST(ParticlesStore, EachOptionalGroupIsAllocatedOnlyWhenRequested) {
    constexpr int D = TestFixture::D;
    ParticleOptions gradient_only;
    gradient_only.gradient_group = true;
    const auto with_gradient = allocatedFields(Particles<D>(4, gradient_only));
    for (const auto& name : kGradientGroup) EXPECT_TRUE(contains(with_gradient, name)) << name;
    for (const auto& name : kEvolvedStressGroup) EXPECT_FALSE(contains(with_gradient, name)) << name;

    ParticleOptions stress_only;
    stress_only.evolved_stress_group = true;
    stress_only.n_hist_max           = 3;
    const auto with_stress = allocatedFields(Particles<D>(4, stress_only));
    for (const auto& name : kGradientGroup) EXPECT_FALSE(contains(with_stress, name)) << name;
    for (const auto& name : kEvolvedStressGroup) EXPECT_TRUE(contains(with_stress, name)) << name;
    for (const auto& name : kThermoGroup) EXPECT_FALSE(contains(with_stress, name)) << name;

    ParticleOptions thermo_only;
    thermo_only.thermo_group = true;
    const auto with_thermo   = allocatedFields(Particles<D>(4, thermo_only));
    for (const auto& name : kThermoGroup) EXPECT_TRUE(contains(with_thermo, name)) << name;
    for (const auto& name : kGradientGroup) EXPECT_FALSE(contains(with_thermo, name)) << name;
}

TEST(FieldDescriptors, CarryTheSpecHaloPointsAndClasses) {
    using sphiros::FieldClass;
    using sphiros::HaloPoint;
    auto find = [](std::string_view name) {
        for (const auto& f : sphiros::kFieldDescriptors)
            if (f.name == name) return f;
        ADD_FAILURE() << "no descriptor " << name;
        return sphiros::kFieldDescriptors[0];
    };
    // Spec §3 table and §6.3 stages 3 and 6.
    for (auto name : {"mass", "part_id", "global_id", "x", "v", "rho", "u", "s", "history", "h", "p", "c"})
        EXPECT_EQ(find(name).halo, HaloPoint::One) << name;
    for (auto name : {"omega", "grad_v"}) EXPECT_EQ(find(name).halo, HaloPoint::Two) << name;
    for (auto name : {"rho_half", "u_half", "v_half", "s_half", "sigma_dev", "temperature", "void_fraction", "dvdt",
                      "drhodt", "dudt", "dsdt"})
        EXPECT_EQ(find(name).halo, HaloPoint::None) << name;

    EXPECT_EQ(find("global_id").field_class, FieldClass::Constant);
    EXPECT_EQ(find("u").field_class, FieldClass::Evolved);
    EXPECT_EQ(find("v_half").field_class, FieldClass::CrossStep);
    EXPECT_EQ(find("omega").field_class, FieldClass::Derived);
    EXPECT_EQ(find("dudt").field_class, FieldClass::Rate);

    // Checkpoints hold constant, evolved, cross-step fields and the previous rates (spec §3, §11).
    EXPECT_TRUE(sphiros::inCheckpoint(FieldClass::Rate));
    EXPECT_TRUE(sphiros::inCheckpoint(FieldClass::CrossStep));
    EXPECT_FALSE(sphiros::inCheckpoint(FieldClass::Derived));

    // x, global id and part_id are always written (spec §11); the input's example fields are selectable.
    for (auto name : {"x", "global_id", "part_id"})
        EXPECT_EQ(find(name).output, sphiros::OutputFlag::Always) << name;
    for (auto name : {"rho", "p", "u", "v", "h"})
        EXPECT_EQ(find(name).output, sphiros::OutputFlag::Selectable) << name;
}

}  // namespace
