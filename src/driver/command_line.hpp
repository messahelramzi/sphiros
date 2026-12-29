/// \file
/// The command line (spec §10): sphiros <input.yaml> [--restart <checkpoint.vtkhdf>].
#pragma once

#include <CLI/CLI.hpp>

#include <memory>
#include <optional>
#include <string>

namespace sphiros::driver {

/// The parsed command line.
struct CommandLine {
    std::string input;                   ///< the input file (YAML)
    std::optional<std::string> restart;  ///< the checkpoint to restart from (--restart), if any
};

/// A CLI11 app that fills `out` when it parses; the caller keeps `out` alive and turns CLI::ParseError
/// into the exit status with app.exit(e) (which also prints --help).
inline std::unique_ptr<CLI::App> makeCommandLineApp(CommandLine& out) {
    auto app = std::make_unique<CLI::App>("SPHIROS: Smoothed Particle Hydrodynamics for InteRactions On KokkoS", "sphiros");
    app->add_option("input", out.input, "Input YAML file")->required();
    app->add_option("--restart", out.restart, "Continue from a checkpoint (VTKHDF)");
    return app;
}

}  // namespace sphiros::driver
