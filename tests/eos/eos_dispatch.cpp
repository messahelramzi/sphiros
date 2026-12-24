// Mixed per-Particle EOS dispatch (spec §4, ADR 0002/0004): one kernel over Particles of several Parts,
// each Part pointing at an instance of a different EOS type, matches each instance called on the host.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include "eos/eos_types.hpp"

namespace {

using sphiros::EOSTable;
using sphiros::IdealGas;
using sphiros::PressureSound;
using sphiros::Real;
using sphiros::StiffenedGas;
using sphiros::TypeRef;

constexpr int kParts = 3;
using PartRefs       = Kokkos::Array<TypeRef, kParts>;

// What the EOS stage does (spec §6.3 stage 2): Part -> (tag, slot), then the tag + switch per Particle.
void evalEOSStage(const EOSTable& table, const PartRefs& part_eos, const Kokkos::View<const int*>& part_id,
                  const Kokkos::View<const Real*>& rho, const Kokkos::View<const Real*>& u,
                  const Kokkos::View<Real*>& p, const Kokkos::View<Real*>& c) {
    Kokkos::parallel_for(
        "test::evalEOSStage", rho.extent(0), KOKKOS_LAMBDA(const int i) {
            const PressureSound pc = sphiros::evalEOS(table, part_eos[part_id(i)], rho(i), u(i));
            p(i)                   = pc.p;
            c(i)                   = pc.c;
        });
}

TEST(EOSDispatch, MixedPerParticleDispatchMatchesEachPartsInstanceOnTheHost) {
    const IdealGas left(std::array<Real, 2>{1.4, 1.0e-6});
    const IdealGas right(std::array<Real, 2>{5.0 / 3.0, 0.0});
    const StiffenedGas core(std::array<Real, 3>{1.4, 0.5, 0.0});

    EOSTable table;
    PartRefs part_eos;
    part_eos[0] = table.add(left);
    part_eos[1] = table.add(core);   // a different type in the middle Part
    part_eos[2] = table.add(right);  // a second instance of the first type
    EXPECT_EQ(part_eos[0].tag, part_eos[2].tag);
    EXPECT_NE(part_eos[0].slot, part_eos[2].slot);
    EXPECT_NE(part_eos[0].tag, part_eos[1].tag);

    // Parts interleaved, as after spatial sorting and ghost append: no grouping by Part.
    const int n = 97;
    Kokkos::View<int*> part_id("part_id", n);
    Kokkos::View<Real*> rho("rho", n), u("u", n), p("p", n), c("c", n);
    auto part_h = Kokkos::create_mirror(part_id);
    auto rho_h  = Kokkos::create_mirror(rho);
    auto u_h    = Kokkos::create_mirror(u);
    for (int i = 0; i < n; ++i) {
        part_h(i) = (i * 7 + i / 5) % kParts;
        rho_h(i)  = 0.5 + 0.015 * i;
        u_h(i)    = 2.0 + 0.02 * ((i * 13) % 97);
    }
    Kokkos::deep_copy(part_id, part_h);
    Kokkos::deep_copy(rho, rho_h);
    Kokkos::deep_copy(u, u_h);

    evalEOSStage(table, part_eos, part_id, rho, u, p, c);

    auto p_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p);
    auto c_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, c);
    for (int i = 0; i < n; ++i) {
        const PressureSound expected = part_h(i) == 0   ? left.eval(rho_h(i), u_h(i))
                                       : part_h(i) == 1 ? core.eval(rho_h(i), u_h(i))
                                                        : right.eval(rho_h(i), u_h(i));
        EXPECT_DOUBLE_EQ(p_h(i), expected.p) << "particle " << i << " part " << part_h(i);
        EXPECT_DOUBLE_EQ(c_h(i), expected.c) << "particle " << i << " part " << part_h(i);
    }
}

TEST(EOSDispatch, ExceedingATypesCapacityIsAnErrorNamingTheTypeAndTheLimit) {
    EOSTable table;
    const IdealGas gas(std::array<Real, 2>{1.4, 0.0});
    for (int k = 0; k < SPHIROS_TYPE_CAPACITY; ++k) EXPECT_EQ(table.add(gas).slot, k);
    EXPECT_EQ(table.count<IdealGas>(), SPHIROS_TYPE_CAPACITY);
    EXPECT_EQ(table.count<StiffenedGas>(), 0);

    try {
        table.add(gas);
        FAIL() << "no error past the capacity";
    } catch (const std::length_error& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("IdealGas"), std::string::npos) << message;
        EXPECT_NE(message.find(std::to_string(SPHIROS_TYPE_CAPACITY)), std::string::npos) << message;
    }
    // Other types keep their own capacity.
    EXPECT_EQ(table.add(StiffenedGas(std::array<Real, 3>{1.4, 0.0, 0.0})).slot, 0);
}

}  // namespace
