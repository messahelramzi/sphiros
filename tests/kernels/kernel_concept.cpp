// The KernelType concept admits the real kernels and rejects types that break DEV-02 / DEV-04.
// These are compile-time checks: the file fails to build if the concept is wrong.
#include <gtest/gtest.h>

#include <array>
#include <string>

#include "kernels/kernel_types.hpp"

// A named namespace: nvcc reports (#177) the members of an anonymous namespace's types that only the
// static_asserts use.
namespace kernel_concept_test {

using sphiros::KernelBase;
using sphiros::KernelType;
using sphiros::Param;
using sphiros::Real;

// A complete kernel, used as the model of each broken variant below.
struct Good : KernelBase<Good> {
    static constexpr const char* name = "Good";
    static constexpr std::array<Param, 0> params{};
    static constexpr Real kappa       = 1.0;
    static constexpr Real default_eta = 1.2;
    template <int D>
    KOKKOS_FUNCTION static constexpr Real sigma() {
        return 1;
    }
    Good() = default;
    explicit Good(const std::array<Real, 0>&) {}
    template <int D>
    KOKKOS_FUNCTION Real WImpl(Real, Real) const {
        return 0;
    }
    template <int D>
    KOKKOS_FUNCTION Real gradWFactorImpl(Real, Real) const {
        return 0;
    }
    template <int D>
    KOKKOS_FUNCTION Real dWdhImpl(Real, Real) const {
        return 0;
    }
};

// No ∂W/∂h: the grad-h Ω term needs it for every kernel (DEV-04).
struct NoDWdh : KernelBase<NoDWdh> {
    static constexpr const char* name = "NoDWdh";
    static constexpr std::array<Param, 0> params{};
    static constexpr Real kappa       = 1.0;
    static constexpr Real default_eta = 1.2;
    template <int D>
    KOKKOS_FUNCTION static constexpr Real sigma() {
        return 1;
    }
    NoDWdh() = default;
    explicit NoDWdh(const std::array<Real, 0>&) {}
    template <int D>
    KOKKOS_FUNCTION Real WImpl(Real, Real) const {
        return 0;
    }
    template <int D>
    KOKKOS_FUNCTION Real gradWFactorImpl(Real, Real) const {
        return 0;
    }
};

// No support factor κ: the neighbour search could not size its query spheres.
struct NoKappa : KernelBase<NoKappa> {
    static constexpr const char* name = "NoKappa";
    static constexpr std::array<Param, 0> params{};
    static constexpr Real default_eta = 1.2;
    template <int D>
    KOKKOS_FUNCTION static constexpr Real sigma() {
        return 1;
    }
    NoKappa() = default;
    explicit NoKappa(const std::array<Real, 0>&) {}
    template <int D>
    KOKKOS_FUNCTION Real WImpl(Real, Real) const {
        return 0;
    }
    template <int D>
    KOKKOS_FUNCTION Real gradWFactorImpl(Real, Real) const {
        return 0;
    }
    template <int D>
    KOKKOS_FUNCTION Real dWdhImpl(Real, Real) const {
        return 0;
    }
};

// No default η: the input's solver.kernel.eta falls back to it.
struct NoDefaultEta : KernelBase<NoDefaultEta> {
    static constexpr const char* name = "NoDefaultEta";
    static constexpr std::array<Param, 0> params{};
    static constexpr Real kappa = 1.0;
    template <int D>
    KOKKOS_FUNCTION static constexpr Real sigma() {
        return 1;
    }
    NoDefaultEta() = default;
    explicit NoDefaultEta(const std::array<Real, 0>&) {}
    template <int D>
    KOKKOS_FUNCTION Real WImpl(Real, Real) const {
        return 0;
    }
    template <int D>
    KOKKOS_FUNCTION Real gradWFactorImpl(Real, Real) const {
        return 0;
    }
    template <int D>
    KOKKOS_FUNCTION Real dWdhImpl(Real, Real) const {
        return 0;
    }
};

// κ is a run-time value, not a compile-time constant.
struct RuntimeKappa : KernelBase<RuntimeKappa> {
    static constexpr const char* name = "RuntimeKappa";
    static constexpr std::array<Param, 0> params{};
    static inline Real kappa          = 1.0;
    static constexpr Real default_eta = 1.2;
    template <int D>
    KOKKOS_FUNCTION static constexpr Real sigma() {
        return 1;
    }
    RuntimeKappa() = default;
    explicit RuntimeKappa(const std::array<Real, 0>&) {}
    template <int D>
    KOKKOS_FUNCTION Real WImpl(Real, Real) const {
        return 0;
    }
    template <int D>
    KOKKOS_FUNCTION Real gradWFactorImpl(Real, Real) const {
        return 0;
    }
    template <int D>
    KOKKOS_FUNCTION Real dWdhImpl(Real, Real) const {
        return 0;
    }
};

// Holds a std::string: not trivially copyable, so it cannot be captured by value (DEV-02).
struct NotTriviallyCopyable : KernelBase<NotTriviallyCopyable> {
    static constexpr const char* name = "NotTriviallyCopyable";
    static constexpr std::array<Param, 0> params{};
    static constexpr Real kappa       = 1.0;
    static constexpr Real default_eta = 1.2;
    std::string label;
    template <int D>
    KOKKOS_FUNCTION static constexpr Real sigma() {
        return 1;
    }
    NotTriviallyCopyable() = default;
    explicit NotTriviallyCopyable(const std::array<Real, 0>&) {}
    template <int D>
    KOKKOS_FUNCTION Real WImpl(Real, Real) const {
        return 0;
    }
    template <int D>
    KOKKOS_FUNCTION Real gradWFactorImpl(Real, Real) const {
        return 0;
    }
    template <int D>
    KOKKOS_FUNCTION Real dWdhImpl(Real, Real) const {
        return 0;
    }
};

static_assert(KernelType<sphiros::Gaussian>);
static_assert(KernelType<sphiros::CubicSpline>);
static_assert(KernelType<sphiros::QuarticSpline>);
static_assert(KernelType<sphiros::QuinticSpline>);
static_assert(KernelType<sphiros::WendlandC2>);
static_assert(KernelType<sphiros::WendlandC4>);
static_assert(KernelType<sphiros::WendlandC6>);
static_assert(KernelType<sphiros::Sinc>);  // σ_D a member: its normalisation depends on n
static_assert(KernelType<Good>);
static_assert(!KernelType<NoDWdh>);
static_assert(!KernelType<NoKappa>);
static_assert(!KernelType<NoDefaultEta>);
static_assert(!KernelType<RuntimeKappa>);
static_assert(!KernelType<NotTriviallyCopyable>);

TEST(KernelConcept, AdmitsTheKernelsAndRejectsBrokenTypesAtCompileTime) { SUCCEED(); }

}  // namespace kernel_concept_test
