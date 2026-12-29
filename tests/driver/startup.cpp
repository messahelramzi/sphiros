// driver::dispatch: the input's one-per-Simulation choices reach the matching template
// instantiation, and a combination the build trimmed is a start-up error. Also the command line.
#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "driver/command_line.hpp"
#include "driver/startup.hpp"

namespace {

using sphiros::CubicSpline;
using sphiros::Discretisation;
using sphiros::Gaussian;
using sphiros::Integrator;
using sphiros::kTagOf;
using sphiros::KernelTypes;
using sphiros::input::InputError;
using sphiros::input::SimulationInput;

// Records the template arguments it was called with.
struct Probe {
    std::string seen;
    template <int D, class K, Discretisation Disc, Integrator I>
    void operator()() {
        seen = std::to_string(D) + " " + K::name + " " + std::to_string(static_cast<int>(Disc)) + " " +
               (I == Integrator::leapfrog ? "leapfrog" : "?");
    }
};

SimulationInput inputWith(int d, int kernel, Discretisation disc) {
    SimulationInput in;
    in.file                 = "t.yaml";
    in.simulation.dimension = d;
    in.solver.kernel        = kernel;
    in.solver.discretisation = disc;
    return in;
}

// Every kernel of the type list with its index, the input's solver.kernel.
template <std::size_t... Is>
std::vector<std::pair<int, std::string>> kernelsOf(std::index_sequence<Is...>) {
    return {std::pair{static_cast<int>(Is), std::string(sphiros::TypeAt<KernelTypes, Is>::name)}...};
}

TEST(Startup, EveryCombinationReachesItsInstantiation) {
    const auto kernels = kernelsOf(std::make_index_sequence<KernelTypes::size>{});
    ASSERT_EQ(kernels.size(), 8u);
    for (const int d : {1, 2, 3}) {
        for (const auto& [kernel, name] : kernels) {
            for (const auto& [disc, code] : {std::pair{Discretisation::number_density, "0"},
                                             std::pair{Discretisation::mass, "1"}, std::pair{Discretisation::volume, "2"}}) {
                Probe probe;
                sphiros::driver::dispatch(inputWith(d, kernel, disc), probe);
                EXPECT_EQ(probe.seen, std::to_string(d) + " " + name + " " + code + " leapfrog");
            }
        }
    }
}

// A build configured with SPHIROS_DIMENSIONS=1;3 and SPHIROS_KERNELS=Gaussian.
struct TrimmedBuild {
    template <int D>
    static constexpr bool dimension = D != 2;
    template <class K>
    static constexpr bool kernel = std::is_same_v<K, Gaussian>;
};

std::string errorFor(const SimulationInput& in) {
    Probe probe;
    try {
        sphiros::driver::dispatch<TrimmedBuild>(in, probe);
    } catch (const InputError& e) {
        return e.what();
    }
    return "<no error, reached " + probe.seen + ">";
}

// SPHIROS_KERNELS is matched by whole names: a name that starts another one is not that one.
TEST(Startup, AKernelListMatchesWholeNames) {
    using sphiros::driver::detail::listsName;
    static_assert(listsName(";Gaussian;WendlandC4Extra;", "WendlandC4Extra"));
    static_assert(!listsName(";Gaussian;WendlandC4Extra;", "WendlandC4"));
    static_assert(!listsName(";GaussianX;", "Gaussian"));
    static_assert(listsName(";GaussianX;Gaussian;", "Gaussian"));
    static_assert(!listsName(";;", "Sinc"));
    EXPECT_TRUE((sphiros::driver::BuiltFromConfig::kernel<Gaussian>));
}

TEST(Startup, ATrimmedCombinationIsAStartUpError) {
    EXPECT_EQ(errorFor(inputWith(2, kTagOf<KernelTypes, Gaussian>, Discretisation::number_density)),
              "t.yaml: simulation: dimension 2 is not built in this executable (SPHIROS_DIMENSIONS)");
    EXPECT_EQ(errorFor(inputWith(3, kTagOf<KernelTypes, CubicSpline>, Discretisation::number_density)),
              "t.yaml: solver.kernel: kernel CubicSpline is not built in this executable (SPHIROS_KERNELS)");
    EXPECT_EQ(errorFor(inputWith(3, kTagOf<KernelTypes, Gaussian>, Discretisation::mass)),
              "<no error, reached 3 Gaussian 1 leapfrog>");
}

// ---- command line -----------------------------------------------------------------------------------

sphiros::driver::CommandLine parsed(const std::string& args) {
    sphiros::driver::CommandLine cl;
    auto app = sphiros::driver::makeCommandLineApp(cl);
    app->parse(args, /*program_name_included=*/true);
    return cl;
}

TEST(CommandLine, TakesTheInputFileAndAnOptionalRestart) {
    const auto plain = parsed("sphiros examples/sod.yaml");
    EXPECT_EQ(plain.input, "examples/sod.yaml");
    EXPECT_FALSE(plain.restart.has_value());

    const auto restart = parsed("sphiros run.yaml --restart chk/sod_000500.vtkhdf");
    EXPECT_EQ(restart.input, "run.yaml");
    EXPECT_EQ(restart.restart, "chk/sod_000500.vtkhdf");
}

TEST(CommandLine, RejectsAMissingInputAndUnknownOptions) {
    EXPECT_THROW(parsed("sphiros"), CLI::RequiredError);
    EXPECT_THROW(parsed("sphiros run.yaml --frobnicate"), CLI::ExtrasError);
}

}  // namespace
