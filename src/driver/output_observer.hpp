// The `output` observer (spec §10, §11): VTKHDF files `<prefix>_NNNNNN.vtkhdf`, numbered by output,
// and `<prefix>.vtkhdf.series`, ParaView's JSON file-series index (name and time per file), rewritten
// by rank 0 after each output.
//
// every.steps writes when step % steps == 0. every.time writes at t = k·every, k = 0, 1, …: the
// observer asks the time loop to land there exactly (user, 2026-12-24), so each file is at its time.
#pragma once

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/real.hpp"
#include "driver/time_loop.hpp"
#include "input/simulation_input.hpp"
#include "io/vtkhdf_staging.hpp"
#include "particles/particles.hpp"

namespace sphiros {

template <int D>
class OutputWriter {
   public:
    /// Checks the selected fields against the store's groups (a start-up error, not a mid-run one), and
    /// rank 0 creates the prefix's directory. Collective over `comm`.
    OutputWriter(input::OutputConfig config, std::string units, const Particles<D>& particles, MPI_Comm comm)
        : config_(std::move(config)), units_(std::move(units)), comm_(comm) {
        if (!config_.every.steps == !config_.every.time)
            throw std::invalid_argument("output: every needs exactly one of steps and time");
        for (const FieldId id : config_.fields)
            if (!particles.allocated(descriptor(id).group))
                throw std::invalid_argument("output: fields: " + std::string(descriptor(id).name) +
                                            " is not allocated: no Part's material model needs it");
        MPI_Comm_rank(comm_, &rank_);
        const std::filesystem::path dir = std::filesystem::path(config_.prefix).parent_path();
        int failed = 0;
        if (rank_ == 0 && !dir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            failed = ec ? 1 : 0;
        }
        MPI_Bcast(&failed, 1, MPI_INT, 0, comm_);
        if (failed) throw std::runtime_error("output: cannot create the directory " + dir.string());
    }

    OutputWriter(const OutputWriter&)            = delete;  // observer() captures this
    OutputWriter& operator=(const OutputWriter&) = delete;

    /// The observer for the time loop. The writer must outlive it.
    Observer<D> observer() {
        Observer<D> o([this](const Particles<D>& p, const Clock& c) { observe(p, c); });
        if (config_.every.time) o.next_time = [this](const Clock& c) { return nextTime(c); };
        return o;
    }

    /// The files written so far, in order, with their times.
    const std::vector<std::pair<std::string, Real>>& files() const { return files_; }

   private:
    /// The tolerance of "t is at k·every": the loop lands on k·every exactly, this absorbs rounding.
    Real slack() const { return 1e-9 * *config_.every.time; }

    std::optional<Real> nextTime(const Clock& c) const {
        const Real every = *config_.every.time;
        return every * (std::floor((c.time + slack()) / every) + 1);
    }

    bool due(const Clock& c) const {
        if (config_.every.steps) return c.step % *config_.every.steps == 0;
        const Real every = *config_.every.time;
        const Real k     = std::round(c.time / every);
        return std::abs(c.time - k * every) <= slack();
    }

    void observe(const Particles<D>& particles, const Clock& clock) {
        if (!due(clock)) return;
        char index[16];
        std::snprintf(index, sizeof index, "_%06zu", files_.size());
        const std::string path = config_.prefix + index + ".vtkhdf";
        staging_.write(particles, config_.fields, {clock.time, clock.step, units_}, path, comm_);
        files_.emplace_back(std::filesystem::path(path).filename().string(), clock.time);
        if (rank_ == 0) writeSeries();
    }

    static std::string jsonEscaped(const std::string& s) {
        std::string out;
        for (const char ch : s) {
            if (ch == '"' || ch == '\\') out += '\\';
            out += ch;
        }
        return out;
    }

    void writeSeries() const {
        const std::string path = config_.prefix + ".vtkhdf.series";
        std::ofstream out(path + ".tmp");
        out << "{\n  \"file-series-version\" : \"1.0\",\n  \"files\" : [\n";
        char time[32];
        for (std::size_t i = 0; i < files_.size(); ++i) {
            std::snprintf(time, sizeof time, "%.17g", files_[i].second);
            out << "    { \"name\" : \"" << jsonEscaped(files_[i].first) << "\", \"time\" : " << time << " }"
                << (i + 1 < files_.size() ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
        out.close();
        if (!out) throw std::runtime_error("output: cannot write " + path);
        std::filesystem::rename(path + ".tmp", path);  // a reader never sees a half-written index
    }

    input::OutputConfig config_;
    std::string units_;
    MPI_Comm comm_;
    int rank_ = 0;
    io::VTKHDFStaging<D> staging_;
    std::vector<std::pair<std::string, Real>> files_;
};

}  // namespace sphiros
