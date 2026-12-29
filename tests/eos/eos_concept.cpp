// The EOSType concept admits the real EOS types and rejects types that break DEV-02 / DEV-04.
// These are compile-time checks: the file fails to build if the concept is wrong.
#include <gtest/gtest.h>

#include <array>
#include <string>

#include "eos/eos_types.hpp"

// A named namespace: nvcc reports (#177) the members of an anonymous namespace's types that only the
// static_asserts use.
namespace eos_concept_test {

using sphiros::EOSBase;
using sphiros::EOSType;
using sphiros::Param;
using sphiros::PressureSound;
using sphiros::Real;

// A complete EOS, used as the base of each broken variant below.
struct Good : EOSBase<Good> {
    static constexpr const char* name = "Good";
    static constexpr std::array<Param, 1> params{{sphiros::required("k")}};
    Real k = 0;
    Good()  = default;
    explicit Good(const std::array<Real, 1>& v) : k(v[0]) {}
    KOKKOS_FUNCTION PressureSound evalImpl(Real rho, Real) const { return {k * rho, k}; }
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real, Real, Real) const { return 0; }
};

// Holds a std::string: not trivially copyable, so it cannot be captured by value (DEV-02).
struct NotTriviallyCopyable : EOSBase<NotTriviallyCopyable> {
    static constexpr const char* name = "NotTriviallyCopyable";
    static constexpr std::array<Param, 0> params{};
    std::string label;
    NotTriviallyCopyable() = default;
    explicit NotTriviallyCopyable(const std::array<Real, 0>&) {}
    KOKKOS_FUNCTION PressureSound evalImpl(Real, Real) const { return {0, 0}; }
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real, Real, Real) const { return 0; }
};

// No `name`: input could not refer to it.
struct NoName : EOSBase<NoName> {
    static constexpr std::array<Param, 0> params{};
    NoName() = default;
    explicit NoName(const std::array<Real, 0>&) {}
    KOKKOS_FUNCTION PressureSound evalImpl(Real, Real) const { return {0, 0}; }
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real, Real, Real) const { return 0; }
};

// No energyFromPressureImpl (DEV-04). The base still declares energyFromPressure, so only a concept that
// checks the Impl method catches this.
struct NoInverse : EOSBase<NoInverse> {
    static constexpr const char* name = "NoInverse";
    static constexpr std::array<Param, 0> params{};
    NoInverse() = default;
    explicit NoInverse(const std::array<Real, 0>&) {}
    KOKKOS_FUNCTION PressureSound evalImpl(Real, Real) const { return {0, 0}; }
};

// Not constructible from its declared parameters.
struct NoParamConstructor : EOSBase<NoParamConstructor> {
    static constexpr const char* name = "NoParamConstructor";
    static constexpr std::array<Param, 2> params{{sphiros::required("a"), sphiros::required("b")}};
    KOKKOS_FUNCTION PressureSound evalImpl(Real, Real) const { return {0, 0}; }
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real, Real, Real) const { return 0; }
};

static_assert(EOSType<sphiros::IdealGas>);
static_assert(EOSType<sphiros::StiffenedGas>);
static_assert(EOSType<Good>);
static_assert(!EOSType<NotTriviallyCopyable>);
static_assert(!EOSType<NoName>);
static_assert(!EOSType<NoInverse>);
static_assert(!EOSType<NoParamConstructor>);

static_assert(sphiros::kTagOf<sphiros::EOSTypes, sphiros::IdealGas> == 0);
static_assert(sphiros::kTagOf<sphiros::EOSTypes, sphiros::StiffenedGas> == 1);
static_assert(sphiros::kTagOf<sphiros::EOSTypes, Good> == -1);

TEST(EOSConcept, ChecksAreCompileTime) { SUCCEED(); }

}  // namespace eos_concept_test
