/// \file
/// The `output` observer: VTKHDF files `<prefix>_NNNNNN.vtkhdf`, numbered by output,
/// and `<prefix>.vtkhdf.series`, ParaView's JSON file-series index (name and time per file), rewritten
/// by rank 0 after each output.
///
/// every.steps writes when step % steps == 0. every.time writes at t = k·every, k = 0, 1, …: the
/// observer asks the time loop to land there exactly, so each file is at its time.
///
/// After a restart the numbering goes on from the outputs the run had made up to the
/// checkpoint's tⁿ (tⁿ included: it was observed before the checkpoint was written), and the series
/// keeps the entries up to tⁿ from the existing index, dropping any of a later, abandoned run.
#pragma once

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <fstream>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/profiling.hpp"
#include "common/real.hpp"
#include "driver/prefix_directory.hpp"
#include "driver/time_loop.hpp"
#include "input/simulation_input.hpp"
#include "io/vtkhdf_staging.hpp"
#include "particles/particles.hpp"

namespace sphiros {

/// The `output` observer: writes `<prefix>_NNNNNN.vtkhdf` at the configured steps or times, every rank
/// its own Particles into one file, and keeps the `<prefix>.vtkhdf.series` index up to date.
template <int D>
class OutputWriter {
   public:
    /// Checks the selected fields against the store's groups (a start-up error, not a mid-run one), and
    /// rank 0 creates the prefix's directory. `resume` is the checkpoint's clock after a restart (none
    /// at a cold start). Collective over `comm`.
    OutputWriter(input::OutputConfig config, std::string units, const Particles<D>& particles, MPI_Comm comm,
                 const std::optional<Clock>& resume = std::nullopt)
        : config_(std::move(config)), units_(std::move(units)), comm_(comm) {
        if (!config_.every.steps == !config_.every.time)
            throw std::invalid_argument("output: every needs exactly one of steps and time");
        MPI_Comm_rank(comm_, &rank_);
        // temperature and void_fraction without the thermo group: no Part's EOS knows them, so they are
        // left out of the files (input::particleOptions allocates nothing to hold zeros).
        if (!particles.allocated(FieldGroup::Thermo)) {
            const auto thermo = [](FieldId id) { return descriptor(id).group == FieldGroup::Thermo; };
            if (rank_ == 0 && std::any_of(config_.fields.begin(), config_.fields.end(), thermo))
                std::printf("output: temperature and void_fraction are not written: no Part's EOS gives them\n");
            std::erase_if(config_.fields, thermo);
        }
        for (const FieldId id : config_.fields)
            if (!particles.allocated(descriptor(id).group))
                throw std::invalid_argument("output: fields: " + std::string(descriptor(id).name) +
                                            " is not allocated: no Part's material model needs it");
        detail::createPrefixDirectory(config_.prefix, "output", comm_);
        if (resume) resumeAfter(*resume);
    }

    OutputWriter(const OutputWriter&)            = delete;  ///< not copyable: observer() captures this
    OutputWriter& operator=(const OutputWriter&) = delete;  ///< not copyable: observer() captures this

    /// The observer for the time loop. The writer must outlive it.
    Observer<D> observer() {
        Observer<D> o([this](const Particles<D>& p, const Clock& c) { observe(p, c); });
        if (config_.every.time) o.next_time = [this](const Clock& c) { return nextTime(c); };
        return o;
    }

    /// Calls `prepare` before each write, to fill the fields computed only for output (the thermo group).
    void beforeEachWrite(std::function<void(const Particles<D>&)> prepare) { prepare_ = std::move(prepare); }

    /// The files the series lists, in order, with their times: those written so far (after a restart,
    /// also the earlier ones, which only rank 0 reads back from the series).
    const std::vector<std::pair<std::string, Real>>& files() const { return files_; }

   private:
    /// The tolerance of "t is at k·every": the loop lands on k·every exactly, this absorbs rounding.
    Real slack() const { return 1e-9 * *config_.every.time; }

    /// The next output time after c.time: the next multiple of every.time.
    std::optional<Real> nextTime(const Clock& c) const {
        const Real every = *config_.every.time;
        return every * (std::floor((c.time + slack()) / every) + 1);
    }

    /// Whether an output is due at c: a multiple of every.steps, or a time on a multiple of every.time.
    bool due(const Clock& c) const {
        if (config_.every.steps) return c.step % *config_.every.steps == 0;
        const Real every = *config_.every.time;
        const Real k     = std::round(c.time / every);
        return std::abs(c.time - k * every) <= slack();
    }

    /// Writes the next file if one is due, and rank 0 rewrites the series index.
    void observe(const Particles<D>& particles, const Clock& clock) {
        if (!due(clock)) return;
        const ProfilingRegion region("sphiros::OutputWriter::write");
        char index[16];
        std::snprintf(index, sizeof index, "_%06lld", static_cast<long long>(next_index_++));
        const std::string path = config_.prefix + index + ".vtkhdf";
        if (prepare_) prepare_(particles);
        staging_.write(particles, config_.fields, {clock.time, clock.step, units_}, path, comm_);
        files_.emplace_back(std::filesystem::path(path).filename().string(), clock.time);
        if (rank_ == 0) writeSeries();
    }

    /// The number of outputs up to and including `start`, and the series entries up to then. The pattern
    /// reads back exactly what writeSeries writes; change them together.
    void resumeAfter(const Clock& start) {
        next_index_ = config_.every.steps
                          ? start.step / *config_.every.steps + 1
                          : static_cast<std::int64_t>(std::floor((start.time + slack()) / *config_.every.time)) + 1;
        if (rank_ != 0) return;
        std::ifstream in(config_.prefix + ".vtkhdf.series");
        std::stringstream text;
        text << in.rdbuf();
        const std::string s = text.str();
        const std::regex entry(R"re(\{ "name" : "((?:[^"\\]|\\.)*)", "time" : ([^ }]+) \})re");
        for (auto it = std::sregex_iterator(s.begin(), s.end(), entry); it != std::sregex_iterator(); ++it) {
            const Real t = std::stod((*it)[2].str());
            if (t <= start.time + (config_.every.time ? slack() : 0))
                files_.emplace_back(jsonUnescaped((*it)[1].str()), t);
        }
    }

    /// A JSON string's content with its backslash escapes removed.
    static std::string jsonUnescaped(const std::string& s) {
        std::string out;
        for (std::size_t i = 0; i < s.size(); ++i) out += s[i] == '\\' && i + 1 < s.size() ? s[++i] : s[i];
        return out;
    }

    /// s with `"` and `\\` escaped for a JSON string.
    static std::string jsonEscaped(const std::string& s) {
        std::string out;
        for (const char ch : s) {
            if (ch == '"' || ch == '\\') out += '\\';
            out += ch;
        }
        return out;
    }

    /// Rank 0: writes `<prefix>.vtkhdf.series` through a temporary file and a rename.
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

    input::OutputConfig config_;                        ///< the `output` section
    std::string units_;                                 ///< the Units attribute of every file
    MPI_Comm comm_;                                     ///< the ranks writing each file together
    int rank_ = 0;                                      ///< this rank in comm_
    io::VTKHDFStaging<D> staging_;                      ///< the host copies written from
    std::function<void(const Particles<D>&)> prepare_;  ///< run before each write, if set
    std::int64_t next_index_ = 0;                       ///< the number of the next file
    std::vector<std::pair<std::string, Real>> files_;   ///< the series entries: file name and time
};

}  // namespace sphiros
