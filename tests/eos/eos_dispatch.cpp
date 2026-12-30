// Mixed per-Particle EOS dispatch: one kernel over Particles of several Parts,
// each Part pointing at an instance of a different EOS type, matches each instance called on the host.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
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

// What the EOS stage does: Part -> (tag, slot), then the tag + switch per Particle.
void evalEOSStage(const EOSTable& table, const PartRefs& part_eos, const Kokkos::View<const int*>& part_id,
                  const Kokkos::View<const Real*>& rho, const Kokkos::View<const Real*>& eint,
                  const Kokkos::View<Real*>& p, const Kokkos::View<Real*>& c) {
    Kokkos::parallel_for(
        "test::evalEOSStage", rho.extent(0), KOKKOS_LAMBDA(const int i) {
            const PressureSound pc = sphiros::evalEOS(table, part_eos[part_id(i)], rho(i), eint(i));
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
    Kokkos::View<Real*> rho("rho", n), eint("eint", n), p("p", n), c("c", n);
    auto part_h = Kokkos::create_mirror(part_id);
    auto rho_h  = Kokkos::create_mirror(rho);
    auto eint_h = Kokkos::create_mirror(eint);
    for (int i = 0; i < n; ++i) {
        part_h(i) = (i * 7 + i / 5) % kParts;
        rho_h(i)  = 0.5 + 0.015 * i;
        eint_h(i) = 2.0 + 0.02 * ((i * 13) % 97);
    }
    Kokkos::deep_copy(part_id, part_h);
    Kokkos::deep_copy(rho, rho_h);
    Kokkos::deep_copy(eint, eint_h);

    evalEOSStage(table, part_eos, part_id, rho, eint, p, c);

    auto p_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p);
    auto c_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, c);
    for (int i = 0; i < n; ++i) {
        const PressureSound expected = part_h(i) == 0   ? left.eval(rho_h(i), eint_h(i))
                                       : part_h(i) == 1 ? core.eval(rho_h(i), eint_h(i))
                                                        : right.eval(rho_h(i), eint_h(i));
        EXPECT_DOUBLE_EQ(p_h(i), expected.p) << "particle " << i << " part " << part_h(i);
        EXPECT_DOUBLE_EQ(c_h(i), expected.c) << "particle " << i << " part " << part_h(i);
    }
}

constexpr int kTypes = 6;                               // one instance of each EOS type
using TypeRefs       = Kokkos::Array<TypeRef, kTypes>;  // the instances' table references, by type

// eval, then energyFromPressure at the pressure found, through the table (a free function: CUDA lambdas
// may not live in a test body).
void evalAndInvert(const EOSTable& table, const TypeRefs& refs, const Kokkos::View<const int*>& type,
                   const Kokkos::View<const Real*>& rho, const Kokkos::View<const Real*>& eint,
                   const Kokkos::View<Real*>& p, const Kokkos::View<Real*>& c, const Kokkos::View<Real*>& eint_back) {
    Kokkos::parallel_for(
        "test::everyType", rho.extent(0), KOKKOS_LAMBDA(const int i) {
            const PressureSound pc = sphiros::evalEOS(table, refs[type(i)], rho(i), eint(i));
            p(i)                   = pc.p;
            c(i)                   = pc.c;
            eint_back(i)           = sphiros::energyFromPressure(table, refs[type(i)], rho(i), pc.p, eint(i));
        });
}

TEST(EOSDispatch, EveryEOSTypeDispatchesToItsOwnInstance) {
    // One instance of each type (water, explosive and gas parameters in their own units); every Particle
    // is evaluated through the table and compared with its instance on the host, in eval and in
    // energyFromPressure.
    EOSTable table;
    TypeRefs refs;
    const IdealGas ideal(std::array<Real, 2>{1.4, 0.0});
    const StiffenedGas stiff(std::array<Real, 3>{4.4, 6.0e8, -1.0e12});
    const sphiros::Tait tait(std::array<Real, 5>{1.0, 3.31e9, 7.15, 1.0e6, 0.0});
    const sphiros::JWL jwl(std::array<Real, 7>{1.63, 5.484e12, 9.375e10, 4.94, 1.21, 0.28, 0.74});
    const sphiros::JWLIsentropic isentrope(std::array<Real, 8>{1.84, 8.545, 0.20493, 0.00754, 4.6, 1.35, 0.25, 1.0});
    const sphiros::MieGruneisen gruneisen(std::array<Real, 7>{1.0, 0.1484, 0.11, 1.979, 0.0, 0.0, 3.0});
    refs[0] = table.add(ideal);
    refs[1] = table.add(stiff);
    refs[2] = table.add(tait);
    refs[3] = table.add(jwl);
    refs[4] = table.add(isentrope);
    refs[5] = table.add(gruneisen);
    for (int k = 0; k < kTypes; ++k) EXPECT_EQ(refs[k].tag, k) << "the tag is the index in EOSTypes";

    const int n = 120;
    Kokkos::View<int*> type("type", n);
    Kokkos::View<Real*> rho("rho", n), eint("eint", n), p("p", n), c("c", n), eint_back("eint_back", n);
    auto type_h                = Kokkos::create_mirror(type);
    auto rho_h                 = Kokkos::create_mirror(rho);
    auto eint_h                = Kokkos::create_mirror(eint);
    const Real rho_of[kTypes]  = {1.0, 1000.0, 1.0, 1.63, 1.84, 1.0},
               eint_of[kTypes] = {2.0, 1.0e6, 0.0, 4.0e10, 0.0, 0.01};
    for (int i = 0; i < n; ++i) {
        type_h(i) = (i * 5 + i / 7) % kTypes;
        rho_h(i)  = rho_of[type_h(i)] * (0.9 + 0.002 * i);
        eint_h(i) = eint_of[type_h(i)] * (1.0 + 0.01 * (i % 11));
    }
    Kokkos::deep_copy(type, type_h);
    Kokkos::deep_copy(rho, rho_h);
    Kokkos::deep_copy(eint, eint_h);
    evalAndInvert(table, refs, type, rho, eint, p, c, eint_back);
    auto p_h     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p);
    auto c_h     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, c);
    auto eintb_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, eint_back);
    for (int i = 0; i < n; ++i) {
        const Real r = rho_h(i), e = eint_h(i);
        PressureSound expected{};
        Real e_back = 0;
        switch (type_h(i)) {
            case 0: expected = ideal.eval(r, e), e_back = ideal.energyFromPressure(r, expected.p, e); break;
            case 1: expected = stiff.eval(r, e), e_back = stiff.energyFromPressure(r, expected.p, e); break;
            case 2: expected = tait.eval(r, e), e_back = tait.energyFromPressure(r, expected.p, e); break;
            case 3: expected = jwl.eval(r, e), e_back = jwl.energyFromPressure(r, expected.p, e); break;
            case 4: expected = isentrope.eval(r, e), e_back = isentrope.energyFromPressure(r, expected.p, e); break;
            default: expected = gruneisen.eval(r, e), e_back = gruneisen.energyFromPressure(r, expected.p, e);
        }
        // Device and host may round differently (fused multiply-add on CUDA).
        EXPECT_NEAR(p_h(i), expected.p, 1e-12 * std::abs(expected.p)) << "particle " << i << " type " << type_h(i);
        EXPECT_NEAR(c_h(i), expected.c, 1e-12 * expected.c) << "particle " << i << " type " << type_h(i);
        EXPECT_NEAR(eintb_h(i), e_back, 1e-9 * std::abs(e_back) + 1e-14) << "particle " << i << " type " << type_h(i);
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
