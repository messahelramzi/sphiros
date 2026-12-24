// What a validated input file describes (spec §10): the host-side result of input::parse. Every name
// is resolved: EOS and material-model instances live in their TypeTables and Parts refer to them by
// (tag, slot); Parts are numbered densely in input order (`part_id`).
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/choices.hpp"
#include "common/real.hpp"
#include "common/type_table.hpp"
#include "eos/eos_types.hpp"
#include "material_models/material_model_types.hpp"
#include "particles/field_descriptors.hpp"

namespace sphiros::input {

/// A start-up error in the input. The message names the file, the entry and the key (spec §10).
class InputError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

struct SimulationInfo {
    std::string name;
    int dimension = 0;
    std::string units;  ///< free-text label, copied into output metadata
};

struct PartInfo {
    std::string name;
    std::string eos_name, material_model_name;
    TypeRef eos;
    TypeRef material_model;
};

/// One lattice region: Particles at the cell centres lo + (i + ½)·spacing of a box (spec §10).
struct LatticeRegion {
    int part_id = -1;
    std::vector<Real> lo, hi;  ///< D components each
    Real spacing = 0;
    Real rho = 0;
    Real u   = 0;  ///< specific internal energy; the EOS gives the pressure
    std::vector<Real> v;  ///< D components
};

/// A Part of a VTKHDF initial-Particle file (ADR 0010): its constant mass.
struct FilePart {
    int part_id = -1;
    Real mass   = 0;
};

/// A VTKHDF initial-Particle file (ADR 0010).
struct FileSource {
    std::string path;        ///< as written in the input, relative paths resolved against its directory
    std::string part_field;  ///< point-data array holding each Particle's file Part id
    std::map<std::int64_t, FilePart> part_map;
};

struct Dissipation {  // Price/Zisis coefficients; defaults are the Fortran param.inc values (ADR 0006)
    Real alpha_rho = 0.5, beta_rho = 1.0;
    Real alpha_v = 1.0, beta_v = 2.0;
    Real alpha_u = 0.5, beta_u = 1.0;
    bool conductivity_across_parts = true;
};

enum class InitialDensityMethod { none, summation };

struct InitialDensity {
    InitialDensityMethod method = InitialDensityMethod::none;
    bool shepard                = true;
    Real tolerance              = 1.0e-10;
    int max_iterations          = 50;
};

struct SolverConfig {
    Discretisation discretisation = Discretisation::number_density;
    int kernel                    = -1;  ///< index in KernelTypes
    Real eta                      = 1.2;
    Dissipation dissipation;
    InitialDensity initial_density;
};

struct TimeIntegration {
    Integrator scheme = Integrator::leapfrog;
    Real end_time     = 0;
    std::optional<Real> dt;   ///< exactly one of dt and cfl
    std::optional<Real> cfl;
    std::optional<std::int64_t> max_steps;
};

enum class MirrorType { slip, stick };

struct MirrorPlane {
    std::vector<Real> point, normal;  ///< D components; normal has unit length
    MirrorType type = MirrorType::slip;
};

/// Exactly one of steps and time.
struct Every {
    std::optional<std::int64_t> steps;
    std::optional<Real> time;
};

struct OutputConfig {
    std::string prefix;
    Every every;
    std::vector<FieldId> fields;  ///< selected fields; x, global id and part_id are always written
};

struct CheckpointConfig {
    std::string prefix;
    Every every;
    int keep = 2;
};

struct SimulationInput {
    std::string file;  ///< label used in error messages
    SimulationInfo simulation;
    EOSTable eos;
    MaterialModelTable material_models;
    std::vector<PartInfo> parts;  ///< indexed by part_id
    std::vector<LatticeRegion> lattice;
    std::optional<FileSource> file_source;
    SolverConfig solver;
    TimeIntegration time;
    std::vector<MirrorPlane> mirror_planes;
    std::optional<OutputConfig> output;
    std::optional<CheckpointConfig> checkpoint;
};

/// Parses and validates YAML text. `file` labels error messages; `base_dir` resolves relative paths.
SimulationInput parse(const std::string& yaml_text, const std::string& file, const std::string& base_dir = ".");

/// Reads and parses an input file.
SimulationInput parseFile(const std::string& path);

}  // namespace sphiros::input
