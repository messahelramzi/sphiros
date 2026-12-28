// Checkpoints (spec §11, build ticket 13): a checkpoint written by CheckpointWriter and read back by
// readCheckpoint restores every checkpoint field and the clock bit for bit, each rank holding a
// contiguous block of the file (any rank count), for D = 1, 2, 3 (ticket 15); the observer's naming,
// timing and keep. Runs on 1 and 2 ranks.
#include <gtest/gtest.h>

#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "driver/checkpoint.hpp"
#include "io/vtkhdf_reader.hpp"
#include "io/vtkhdf_writer.hpp"
#include "particles/particles.hpp"

namespace {

using sphiros::Clock;
using sphiros::FieldId;
using sphiros::Particles;
using sphiros::Real;

class PdiEnvironment : public ::testing::Environment {
   public:
    void SetUp() override { session_ = std::make_unique<sphiros::io::PdiSession>(); }
    void TearDown() override { session_.reset(); }

   private:
    std::unique_ptr<sphiros::io::PdiSession> session_;
};
const auto* const kPdi = ::testing::AddGlobalTestEnvironment(new PdiEnvironment);

int rank(MPI_Comm comm = MPI_COMM_WORLD) {
    int r = 0;
    MPI_Comm_rank(comm, &r);
    return r;
}
int ranks(MPI_Comm comm = MPI_COMM_WORLD) {
    int r = 1;
    MPI_Comm_size(comm, &r);
    return r;
}

/// The value of a real field, a function of the global id g and the component k (an independent
/// oracle, not a value the code computes). Not a multiple of a power of two, so no bit is spare.
Real valueOf(FieldId id, std::int64_t g, int k) { return (100.0 * static_cast<int>(id) + 10.0 * g + k) / 3.0; }

/// n Particles with global ids first, first + 1, …; every real field holds valueOf, part_id = g % 3.
template <int D>
Particles<D> filled(std::size_t n, std::int64_t first) {
    Particles<D> p(n + 1, {});
    p.setCounts(n, 0);
    p.assignGlobalIds(first);
    p.forEachField([&](const sphiros::FieldDescriptor& d, auto& view) {
        using V = std::remove_cvref_t<decltype(view)>;
        if (!p.allocated(d.group)) return;
        auto h = Kokkos::create_mirror_view(view);
        for (std::size_t i = 0; i < n; ++i) {
            const std::int64_t g = first + static_cast<std::int64_t>(i);
            if constexpr (std::is_same_v<typename V::value_type, Real>) {
                if constexpr (V::rank == 1) h(i) = valueOf(d.id, g, 0);
                else if constexpr (V::rank == 2) {
                    for (std::size_t k = 0; k < h.extent(1); ++k) h(i, k) = valueOf(d.id, g, static_cast<int>(k));
                } else {
                    for (int a = 0; a < D; ++a)
                        for (int b = 0; b < D; ++b) h(i, a, b) = valueOf(d.id, g, 3 * a + b);
                }
            } else if constexpr (std::is_same_v<typename V::value_type, int>) {
                h(i) = static_cast<int>(g % 3);
            }
        }
        if constexpr (!std::is_same_v<typename V::value_type, std::int64_t>) Kokkos::deep_copy(view, h);
    });
    return p;
}

/// Every checkpoint field of the Owned Particles equals valueOf of its global id, bit for bit; the
/// global ids are first, first + 1, … in store order.
template <int D>
void expectRestored(const Particles<D>& p, std::int64_t first) {
    const auto gid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
    for (std::size_t i = 0; i < p.n_owned(); ++i) ASSERT_EQ(gid(i), first + static_cast<std::int64_t>(i));
    p.forEachField([&](const sphiros::FieldDescriptor& d, const auto& view) {
        using V = std::remove_cvref_t<decltype(view)>;
        if (!p.allocated(d.group) || !sphiros::inCheckpoint(d.field_class)) return;
        const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
        for (std::size_t i = 0; i < p.n_owned(); ++i) {
            const std::int64_t g = gid(i);
            if constexpr (std::is_same_v<typename V::value_type, Real>) {
                if constexpr (V::rank == 1) {  // braces: nvcc rejects EXPECT_EQ unbraced in if constexpr
                    EXPECT_EQ(h(i), valueOf(d.id, g, 0)) << d.name;
                } else if constexpr (V::rank == 2) {
                    for (std::size_t k = 0; k < h.extent(1); ++k) {
                        EXPECT_EQ(h(i, k), valueOf(d.id, g, static_cast<int>(k))) << d.name;
                    }
                }
            } else if constexpr (std::is_same_v<typename V::value_type, int>) {
                EXPECT_EQ(h(i), static_cast<int>(g % 3)) << d.name;
            }
        }
    });
}

std::string tempPrefix(const std::string& name) {
    return ::testing::TempDir() + "sphiros_chk_" + name + "_" + std::to_string(ranks());
}

Clock someClock() {
    Clock c;
    c.time            = 0.1 / 3.0;
    c.step            = 42;
    c.dt_previous     = 1e-3 / 7.0;
    c.min_h_over_vsig = 0.7 / 3.0;
    c.viscous_dt      = 0.2 / 9.0;
    return c;
}

/// Uneven pieces: rank r writes 5 + 2r Particles, so the read blocks do not match the pieces.
std::size_t piece(int r) { return 5 + 2 * static_cast<std::size_t>(r); }

template <int D>
std::string writeUneven(const std::string& name) {
    std::int64_t first = 0;
    for (int r = 0; r < rank(); ++r) first += static_cast<std::int64_t>(piece(r));
    const Particles<D> p = filled<D>(piece(rank()), first);
    sphiros::input::CheckpointConfig config;
    config.prefix = tempPrefix(name);
    sphiros::CheckpointWriter<D> writer(config, "SI", MPI_COMM_WORLD);
    return writer.write(p, someClock());
}

/// The contiguous block of [0, total) that rank r of P reads: equal blocks, the first total mod P ranks
/// one more (an independent statement of the rule).
std::pair<std::int64_t, std::int64_t> block(std::int64_t total, int r, int P) {
    const std::int64_t base = total / P, extra = total % P;
    const std::int64_t first = r * base + std::min<std::int64_t>(r, extra);
    return {first, base + (r < extra ? 1 : 0)};
}

template <class T>
class CheckpointInEveryDimension : public ::testing::Test {};
using Dims = ::testing::Types<std::integral_constant<int, 1>, std::integral_constant<int, 2>,
                              std::integral_constant<int, 3>>;
TYPED_TEST_SUITE(CheckpointInEveryDimension, Dims);

/// name with the dimension appended, so each dimension's test writes its own files.
template <int D>
std::string withDimension(const std::string& name) {
    return name + "_" + std::to_string(D) + "d";
}

TYPED_TEST(CheckpointInEveryDimension, EveryCheckpointFieldAndTheClockComeBackBitForBit) {
    constexpr int D        = TypeParam::value;
    const std::string path = writeUneven<D>(withDimension<D>("round_trip"));
    EXPECT_EQ(path, tempPrefix(withDimension<D>("round_trip")) + "_00000042.vtkhdf");
    const auto restored = sphiros::readCheckpoint<D>(path, {}, MPI_COMM_WORLD);

    std::int64_t total = 0;
    for (int r = 0; r < ranks(); ++r) total += static_cast<std::int64_t>(piece(r));
    const auto [first, count] = block(total, rank(), ranks());
    EXPECT_EQ(restored.particles.n_owned(), static_cast<std::size_t>(count));
    EXPECT_EQ(restored.particles.n_ghost(), 0u);
    expectRestored<D>(restored.particles, first);
    const Clock c = someClock();
    EXPECT_EQ(restored.clock.time, c.time);
    EXPECT_EQ(restored.clock.step, c.step);
    EXPECT_EQ(restored.clock.dt_previous, c.dt_previous);
    EXPECT_EQ(restored.clock.min_h_over_vsig, c.min_h_over_vsig);
    EXPECT_EQ(restored.clock.viscous_dt, c.viscous_dt);
}

TYPED_TEST(CheckpointInEveryDimension, AnotherRankCountReadsItsOwnBlocks) {
    // Written on every rank, read on each rank alone (one rank of its own communicator): the whole file.
    constexpr int D        = TypeParam::value;
    const std::string path = writeUneven<D>(withDimension<D>("other_ranks"));
    const auto restored    = sphiros::readCheckpoint<D>(path, {}, MPI_COMM_SELF);
    std::int64_t total = 0;
    for (int r = 0; r < ranks(); ++r) total += static_cast<std::int64_t>(piece(r));
    EXPECT_EQ(restored.particles.n_owned(), static_cast<std::size_t>(total));
    expectRestored<D>(restored.particles, 0);
}

TYPED_TEST(CheckpointInEveryDimension, ADimensionOtherThanTheInputsIsRefused) {
    constexpr int D        = TypeParam::value;
    const std::string path = writeUneven<D>(withDimension<D>("dimension"));
    if constexpr (D != 1) {
        EXPECT_THROW(sphiros::readCheckpoint<1>(path, {}, MPI_COMM_WORLD), sphiros::io::FileError);
    }
    if constexpr (D != 2) {
        EXPECT_THROW(sphiros::readCheckpoint<2>(path, {}, MPI_COMM_WORLD), sphiros::io::FileError);
    }
    if constexpr (D != 3) {
        EXPECT_THROW(sphiros::readCheckpoint<3>(path, {}, MPI_COMM_WORLD), sphiros::io::FileError);
    }
}

TEST(Checkpoint, AnOutputFileIsNotACheckpoint) {
    const std::string path = tempPrefix("not_a_checkpoint") + ".vtkhdf";
    sphiros::io::VTKHDFStaging<1> staging;
    staging.write(filled<1>(3, 3 * rank()), {FieldId::rho}, {0.0, 0, "SI"}, path, MPI_COMM_WORLD);
    try {
        sphiros::readCheckpoint<1>(path, {}, MPI_COMM_WORLD);
        ADD_FAILURE() << "an output file was read as a checkpoint";
    } catch (const sphiros::io::FileError& e) {
        EXPECT_NE(std::string(e.what()).find("not a SPHiros checkpoint"), std::string::npos) << e.what();
    }
}

// ---- The observer ----------------------------------------------------------------------------------

std::string freshPrefix(const std::string& name) {
    const std::filesystem::path dir = std::filesystem::path(tempPrefix(name));
    if (rank() == 0) std::filesystem::remove_all(dir);
    MPI_Barrier(MPI_COMM_WORLD);
    return (dir / "chk").string();
}

Clock at(std::int64_t step, Real time) {
    Clock c;
    c.step = step;
    c.time = time;
    return c;
}

/// The steps of the prefix's checkpoints on disk, in order.
std::vector<std::int64_t> stepsOnDisk(const std::string& prefix) {
    MPI_Barrier(MPI_COMM_WORLD);
    std::vector<std::int64_t> steps;
    for (std::int64_t s = 0; s < 100; ++s) {
        char suffix[32];
        std::snprintf(suffix, sizeof suffix, "_%08lld.vtkhdf", static_cast<long long>(s));
        if (std::filesystem::exists(prefix + suffix)) steps.push_back(s);
    }
    return steps;
}

TEST(CheckpointObserver, EveryStepsWritesOnMultiplesAfterStepZeroAndKeepsTheLatest) {
    sphiros::input::CheckpointConfig config;
    config.prefix      = freshPrefix("every_steps");
    config.every.steps = 2;
    config.keep        = 2;
    const Particles<1> p = filled<1>(3, 3 * rank());
    sphiros::CheckpointWriter<1> writer(config, "", MPI_COMM_WORLD);
    const auto observer = writer.observer();
    observer.observe(p, at(0, 0.0));
    EXPECT_EQ(stepsOnDisk(config.prefix), std::vector<std::int64_t>{}) << "no checkpoint of t⁰";
    for (std::int64_t s = 1; s <= 7; ++s) observer.observe(p, at(s, 0.1 * s));
    EXPECT_EQ(stepsOnDisk(config.prefix), (std::vector<std::int64_t>{4, 6}));
    EXPECT_FALSE(observer.next_time) << "checkpoints never shorten dt";
}

TEST(CheckpointObserver, EveryTimeWritesAtTheFirstObservationAtOrAfterEachMultiple) {
    sphiros::input::CheckpointConfig config;
    config.prefix     = freshPrefix("every_time");
    config.every.time = 0.1;
    config.keep       = 10;
    const Particles<1> p = filled<1>(2, 2 * rank());
    sphiros::CheckpointWriter<1> writer(config, "", MPI_COMM_WORLD);
    const auto observer = writer.observer();
    const std::vector<Real> times = {0.0, 0.05, 0.1, 0.13, 0.21, 0.25, 0.27, 0.31, 0.52, 0.55, 0.61};
    for (std::size_t s = 0; s < times.size(); ++s) observer.observe(p, at(static_cast<std::int64_t>(s), times[s]));
    // 0.1 (step 2), 0.21 (step 4), 0.31 (step 7), 0.52 (step 8, past 0.4 and 0.5, so 0.55 waits for 0.6),
    // 0.61 (step 10).
    EXPECT_EQ(stepsOnDisk(config.prefix), (std::vector<std::int64_t>{2, 4, 7, 8, 10}));
    EXPECT_FALSE(observer.next_time);
}

TEST(CheckpointObserver, AfterARestartTheEarlierCheckpointsCountTowardsKeep) {
    sphiros::input::CheckpointConfig config;
    config.prefix      = freshPrefix("keep_restart");
    config.every.steps = 2;
    config.keep        = 2;
    const Particles<1> p = filled<1>(3, 3 * rank());
    {
        sphiros::CheckpointWriter<1> first(config, "", MPI_COMM_WORLD);
        const auto observer = first.observer();
        for (std::int64_t s = 0; s <= 8; ++s) observer.observe(p, at(s, 0.1 * s));  // leaves 6 and 8
    }
    // Restart from step 6 (8 belongs to the abandoned run and is overwritten later or left alone).
    sphiros::CheckpointWriter<1> second(config, "", MPI_COMM_WORLD, at(6, 0.6));
    const auto observer = second.observer();
    for (std::int64_t s = 7; s <= 10; ++s) observer.observe(p, at(s, 0.1 * s));
    EXPECT_EQ(stepsOnDisk(config.prefix), (std::vector<std::int64_t>{8, 10}));
}

}  // namespace
