/// \file
/// Checkpoints (spec §11, ADR 0010, build ticket 13): VTKHDF files in the output layout, written through
/// PDI, that a run restarts from exactly.
///
///  - Content, as float64 point data: every constant, evolved and cross-step field and the previous
///    rates (inCheckpoint), with x, global id and part_id as in output; as FieldData, the clock: time,
///    step, dt_{n−1} and the CFL bound at tⁿ, plus the dimension and a format marker.
///  - Written at the observe point, so the fields are those at tⁿ: f^{n−½}, f'ⁿ, fⁿ and xⁿ. The restart
///    then makes step n's update with no extra rate evaluation.
///  - Files `<prefix>_SSSSSSSS.vtkhdf`, SSSSSSSS the step. `every: {steps: n}` writes at steps n, 2n, …;
///    `every: {time: τ}` at the first observation at or after each kτ. Checkpoints never shorten dt
///    (user, 2026-12-25), so turning them on or off leaves the solution unchanged. Only the `keep` latest
///    are kept.
///  - Read in two phases (the count, then the data), each rank a contiguous block of the file whatever
///    the rank count that wrote it; the one-time partition then redistributes the blocks.
#pragma once

#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/profiling.hpp"
#include "common/real.hpp"
#include "driver/decomposition.hpp"
#include "driver/prefix_directory.hpp"
#include "driver/time_loop.hpp"
#include "input/simulation_input.hpp"
#include "io/vtkhdf_reader.hpp"
#include "io/vtkhdf_staging.hpp"
#include "particles/particles.hpp"

namespace sphiros {

namespace detail {

/// The FieldData of a checkpoint beyond TimeValue and Step: the rest of the clock, the dimension, and
/// a marker holding the format version.
inline constexpr const char* kDtPrevious       = "DtPrevious";         ///< dt_{n−1}
inline constexpr const char* kMinHOverVsig     = "MinHOverVsig";       ///< the CFL bound at tⁿ
inline constexpr const char* kViscousDt        = "ViscousDt";          ///< the viscous bound at tⁿ (absent: +∞)
inline constexpr const char* kDimension        = "Dimension";          ///< D
inline constexpr const char* kCheckpointMarker = "SPHirosCheckpoint";  ///< holds kCheckpointFormat
inline constexpr double kCheckpointFormat     = 1;                     ///< the checkpoint format version

/// A checkpoint of an evolved-stress store would need history, which io does not write yet.
inline void refuseEvolvedStress(const ParticleOptions& options) {
    if (options.evolved_stress_group)
        throw std::logic_error("checkpoint: evolved stress is not checkpointed yet (solids, after Sod)");
}

/// The point-data fields of a checkpoint: the allocated checkpoint fields other than those io always
/// writes (x, global id, part_id).
template <int D>
std::vector<FieldId> checkpointFields(const Particles<D>& particles) {
    std::vector<FieldId> fields;
    for (const FieldDescriptor& f : kFieldDescriptors)
        if (inCheckpoint(f.field_class) && f.output != OutputFlag::Always && particles.allocated(f.group))
            fields.push_back(f.id);
    return fields;
}

}  // namespace detail

/// The `checkpoint` observer: writes the restart files at the configured steps or times, every rank
/// its own Particles into one VTKHDF file per checkpoint, and deletes all but the `keep` latest.
template <int D>
class CheckpointWriter {
   public:
    /// `resume` is the checkpoint's clock after a restart (none at a cold start): the earlier checkpoints
    /// of the prefix up to its step then count towards `keep`. Rank 0 creates the prefix's directory.
    /// Collective over `comm`.
    CheckpointWriter(input::CheckpointConfig config, std::string units, MPI_Comm comm,
                     const std::optional<Clock>& resume = std::nullopt)
        : config_(std::move(config)), units_(std::move(units)), comm_(comm) {
        if (config_.every.steps && config_.every.time)
            throw std::invalid_argument("checkpoint: every takes at most one of steps and time");
        if (config_.keep < 1) throw std::invalid_argument("checkpoint: keep must be at least 1");
        MPI_Comm_rank(comm_, &rank_);
        detail::createPrefixDirectory(config_.prefix, "checkpoint", comm_);
        if (config_.every.time) next_k_ = nextMultiple(resume ? resume->time : Real(0));
        if (resume && rank_ == 0) adoptEarlier(resume->step);
    }

    CheckpointWriter(const CheckpointWriter&)            = delete;  ///< not copyable: observer() captures this
    CheckpointWriter& operator=(const CheckpointWriter&) = delete;  ///< not copyable: observer() captures this

    /// The file of the checkpoint at `step`.
    std::string path(std::int64_t step) const {
        char suffix[32];
        std::snprintf(suffix, sizeof suffix, "_%08lld.vtkhdf", static_cast<long long>(step));
        return config_.prefix + suffix;
    }

    /// Writes the checkpoint of `particles` at `clock` and removes the oldest beyond `keep`. Returns its
    /// path. Collective over `comm`.
    std::string write(const Particles<D>& particles, const Clock& clock) {
        const ProfilingRegion region("sphiros::CheckpointWriter::write");
        detail::refuseEvolvedStress(particles.options());
        const std::string file = path(clock.step);
        io::StepInfo info{clock.time, clock.step, units_, {}};
        info.field_data = {{detail::kDtPrevious, clock.dt_previous},
                           {detail::kMinHOverVsig, clock.min_h_over_vsig},
                           {detail::kViscousDt, clock.viscous_dt},
                           {detail::kDimension, static_cast<double>(D)},
                           {detail::kCheckpointMarker, detail::kCheckpointFormat}};
        staging_.writeFields(particles, detail::checkpointFields(particles), info, file, comm_);
        if (rank_ == 0) {
            written_.erase(std::remove(written_.begin(), written_.end(), file), written_.end());
            written_.push_back(file);
            while (written_.size() > static_cast<std::size_t>(config_.keep)) {
                std::error_code ignored;  // already gone is fine
                std::filesystem::remove(written_.front(), ignored);
                written_.pop_front();
            }
        }
        return file;
    }

    /// The observer for the time loop: writes when due. It never asks the loop to land on a time. The
    /// writer must outlive it.
    Observer<D> observer() {
        return Observer<D>([this](const Particles<D>& p, const Clock& c) {
            if (due(c)) write(p, c);
        });
    }

   private:
    /// The tolerance on t when comparing it with a multiple of τ: 1e-9 τ.
    Real slack() const { return 1e-9 * *config_.every.time; }

    /// The k of the first multiple kτ after t.
    std::int64_t nextMultiple(Real t) const {
        return static_cast<std::int64_t>(std::floor((t + slack()) / *config_.every.time)) + 1;
    }

    /// Whether a checkpoint is due at c (and, by time, moves on to the next multiple).
    bool due(const Clock& c) {
        if (config_.every.steps) return c.step > 0 && c.step % *config_.every.steps == 0;
        if (!config_.every.time || c.time + slack() < static_cast<Real>(next_k_) * *config_.every.time) return false;
        next_k_ = nextMultiple(c.time);
        return true;
    }

    /// The prefix's checkpoints up to `step`, oldest first, so that `keep` counts them.
    void adoptEarlier(std::int64_t step) {
        const std::filesystem::path prefix(config_.prefix);
        const std::filesystem::path dir = prefix.parent_path().empty() ? "." : prefix.parent_path();
        const std::regex name(std::regex_replace(prefix.filename().string(), std::regex(R"([.^$|()\[\]{}*+?\\])"), R"(\$&)") +
                              R"(_(\d{8,})\.vtkhdf)");
        std::vector<std::pair<std::int64_t, std::string>> found;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            std::smatch m;
            const std::string file = entry.path().filename().string();
            if (!std::regex_match(file, m, name)) continue;
            const std::int64_t s = std::stoll(m[1].str());
            if (s <= step) found.emplace_back(s, path(s));
        }
        std::sort(found.begin(), found.end());
        for (const auto& f : found) written_.push_back(f.second);
    }

    input::CheckpointConfig config_;  ///< the `checkpoint` section
    std::string units_;               ///< the Units attribute of every file
    MPI_Comm comm_;                   ///< the ranks writing each file together
    int rank_            = 0;         ///< this rank in comm_
    std::int64_t next_k_ = 0;         ///< by time: the k of the next checkpoint time kτ
    io::VTKHDFStaging<D> staging_;    ///< the host copies written from
    std::deque<std::string> written_;  ///< rank 0: the files counted by keep, oldest first
};

/// What a restart starts from.
template <int D>
struct Restored {
    Particles<D> particles;  ///< this rank's block of the checkpoint's Particles, before the partition
    Clock clock;             ///< the clock at the checkpoint's tⁿ
};

/// Reads this rank's contiguous block of the checkpoint at `path` into a store with `options` (the
/// input's): every checkpoint field and the clock, bit for bit. The blocks are the partition's equal
/// blocks, whatever the rank count that wrote the file. Derived fields are left unset: the restart's
/// first update reads none of them. Throws io::FileError if the file is
/// not a checkpoint of this dimension or lacks a field. Every rank reads; no communication.
template <int D>
Restored<D> readCheckpoint(const std::string& path, const ParticleOptions& options, MPI_Comm comm) {
    const ProfilingRegion region("sphiros::readCheckpoint");
    detail::refuseEvolvedStress(options);
    int rank = 0, ranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ranks);
    const std::size_t total     = io::countVTKHDFPoints(path);
    const auto [first, count]   = detail::equalBlock(total, rank, ranks);
    const io::RowRange rows{first, count};
    const PointCloud cloud = io::readVTKHDF(path, rows);

    const auto fail  = [&](const std::string& what) { throw io::FileError(path + ": " + what); };
    const auto field = [&](const char* name) {
        const auto it = cloud.field_data.find(name);
        if (it == cloud.field_data.end() || it->second.size() != 1) fail(std::string("no FieldData/") + name);
        return it->second[0];
    };
    if (!cloud.field_data.contains(detail::kCheckpointMarker)) fail("not a SPHiros checkpoint (an output file?)");
    if (field(detail::kCheckpointMarker) != detail::kCheckpointFormat)
        fail("checkpoint format " + std::to_string(field(detail::kCheckpointMarker)) + ", this build reads " +
             std::to_string(detail::kCheckpointFormat));
    if (field(detail::kDimension) != D)
        fail("a " + std::to_string(static_cast<int>(field(detail::kDimension))) + "D checkpoint, the input is " +
             std::to_string(D) + "D");

    Restored<D> out{Particles<D>(rows.count, options), {}};
    Particles<D>& p = out.particles;
    p.setCounts(rows.count, 0);
    p.forEachField([&](const FieldDescriptor& d, auto& view) {
        if (!p.allocated(d.group) || !inCheckpoint(d.field_class)) return;
        const std::vector<double>* values = &cloud.points;
        int components                    = 3;
        if (d.id != FieldId::x) {
            const auto it = cloud.point_data.find(std::string(d.name));
            if (it == cloud.point_data.end()) fail("no PointData/" + std::string(d.name));
            values     = &it->second.values;
            components = it->second.components;
        }
        using V           = std::remove_cvref_t<decltype(view)>;
        const int expected = d.kind == FieldKind::Vector ? 3 : 1;
        if (components != expected)
            fail("PointData/" + std::string(d.name) + " has " + std::to_string(components) + " components, expected " +
                 std::to_string(expected));
        auto h = Kokkos::create_mirror_view(view);
        for (std::size_t i = 0; i < rows.count; ++i) {
            if constexpr (V::rank == 1) {
                h(i) = static_cast<typename V::non_const_value_type>((*values)[i]);
            } else if constexpr (V::rank == 2) {
                for (int k = 0; k < D; ++k) h(i, k) = (*values)[3 * i + k];
            }
        }
        Kokkos::deep_copy(view, h);
    });
    out.clock.time            = field("TimeValue");
    out.clock.step            = static_cast<std::int64_t>(field("Step"));
    out.clock.dt_previous     = field(detail::kDtPrevious);
    out.clock.min_h_over_vsig = field(detail::kMinHOverVsig);
    if (cloud.field_data.contains(detail::kViscousDt)) out.clock.viscous_dt = field(detail::kViscousDt);
    return out;
}

}  // namespace sphiros
