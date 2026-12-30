/// \file
/// What a validated input file describes: the host-side result of input::parse. Every name
/// is resolved: EOS and material-model instances live in their TypeTables and Parts refer to them by
/// (tag, slot); Parts are numbered densely in input order (`part_id`).
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/choices.hpp"
#include "common/dissipation.hpp"
#include "common/periodic.hpp"
#include "common/real.hpp"
#include "common/type_table.hpp"
#include "eos/eos_types.hpp"
#include "material_models/material_model_types.hpp"
#include "particles/field_descriptors.hpp"

namespace sphiros::input {

/// A start-up error in the input. The message names the file, the entry and the key.
class InputError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

/// The `simulation` section.
struct SimulationInfo {
    std::string name;   ///< the run's name
    int dimension = 0;  ///< D: 1, 2 or 3
    std::string units;  ///< free-text label, copied into output metadata
};

/// One entry of `parts`: a set of Particles sharing an EOS instance and a material model instance.
struct PartInfo {
    std::string name;                 ///< the Part's name, referred to by `particles`
    std::string eos_name;             ///< the name of its `eos` entry
    std::string material_model_name;  ///< the name of its `material_models` entry
    TypeRef eos;                      ///< its EOS instance in SimulationInput::eos
    TypeRef material_model;           ///< its material model instance in SimulationInput::material_models
};

/// One lattice region: Particles at the cell centres lo + (i + ½)·spacing of a box.
struct LatticeRegion {
    int part_id = -1;      ///< the Part of its Particles
    std::vector<Real> lo;  ///< the box's lower corner, D components
    std::vector<Real> hi;  ///< the box's upper corner, D components
    Real spacing = 0;      ///< the lattice spacing
    Real rho     = 0;      ///< density
    Real eint    = 0;      ///< specific internal energy; the EOS gives the pressure
    std::vector<Real> v;   ///< D components
};

/// A Part of a VTKHDF initial-Particle file: its constant mass.
struct FilePart {
    int part_id = -1;  ///< the SPHIROS Part the file Part maps to
    Real mass   = 0;   ///< the mass of each of its Particles
};

/// A VTKHDF initial-Particle file.
struct FileSource {
    std::string path;        ///< as written in the input, relative paths resolved against its directory
    std::string part_field;  ///< point-data array holding each Particle's file Part id
    std::map<std::int64_t, FilePart> part_map;  ///< file Part id → its Part and mass
};

using sphiros::Dissipation;

/// How the initial densities are set: `none` keeps the input's, `summation` recomputes them by the SPH
/// density sum, consistent with h.
enum class InitialDensityMethod { none, summation };

/// `solver.initial_density`.
struct InitialDensity {
    InitialDensityMethod method = InitialDensityMethod::none;  ///< none or summation
    bool shepard                = true;                        ///< apply the Shepard filter after the Newton solve
    Real tolerance              = 1.0e-10;                     ///< the relative tolerance of the Newton solve for h
    int max_iterations          = 50;                          ///< the Newton solve's iteration limit
};

/// The `solver` section.
struct SolverConfig {
    Discretisation discretisation = Discretisation::number_density;  ///< the SPH discretisation
    int kernel                    = -1;                              ///< index in KernelTypes
    std::vector<Real> kernel_params;  ///< the kernel's parameter values, in its `params` order
    /// The smoothing-length factor η: h = η (m/ρ)^{1/D}. The parser sets the kernel's default_eta when the
    /// input leaves it out.
    Real eta = 1.2;
    Dissipation dissipation;         ///< the artificial dissipation's coefficients
    InitialDensity initial_density;  ///< how the initial densities are set
};

/// The `time_integration` section.
struct TimeIntegration {
    Integrator scheme = Integrator::leapfrog;  ///< the time integrator
    Real end_time     = 0;                     ///< the time the run stops at
    std::optional<Real> dt;                    ///< exactly one of dt and cfl
    std::optional<Real> cfl;                   ///< the CFL number of the variable time step
    std::optional<std::int64_t> max_steps;     ///< a step limit, if any
    /// A dt below this (or NaN) stops the run with a checkpoint to debug from.
    Real dt_min = 1.0e-30;
};

/// One entry of `boundaries.mirror_planes`.
struct MirrorPlane {
    std::vector<Real> point;             ///< a point on the plane, D components
    std::vector<Real> normal;            ///< the outward unit normal, D components
    MirrorType type = MirrorType::slip;  ///< slip or stick
    std::vector<Real> velocity;          ///< a stick wall's tangential velocity, D components (0 if not given)
};

/// Exactly one of steps and time.
struct Every {
    std::optional<std::int64_t> steps;  ///< every this many steps
    std::optional<Real> time;           ///< at every multiple of this time
};

/// The `output` section.
struct OutputConfig {
    std::string prefix;           ///< the files' path prefix
    Every every;                  ///< when to write
    std::vector<FieldId> fields;  ///< selected fields; x, global id and part_id are always written
};

/// The `checkpoint` section.
struct CheckpointConfig {
    std::string prefix;  ///< the files' path prefix
    Every every;         ///< when to write (at most one of steps and time)
    int keep = 2;        ///< how many of the latest checkpoints are kept
};

/// A whole parsed and validated input file.
struct SimulationInput {
    std::string file;                            ///< label used in error messages
    SimulationInfo simulation;                   ///< `simulation`
    EOSTable eos;                                ///< the `eos` instances, by type
    MaterialModelTable material_models;          ///< the `material_models` instances, by type
    std::vector<PartInfo> parts;                 ///< indexed by part_id
    std::vector<LatticeRegion> lattice;          ///< `particles.lattice`
    std::optional<FileSource> file_source;       ///< `particles.file`
    SolverConfig solver;                         ///< `solver`
    TimeIntegration time;                        ///< `time_integration`
    std::vector<MirrorPlane> mirror_planes;      ///< `boundaries.mirror_planes`
    std::vector<PeriodicAxis> periodic;          ///< `boundaries.periodic`
    std::optional<OutputConfig> output;          ///< `output`, if given
    std::optional<CheckpointConfig> checkpoint;  ///< `checkpoint`, if given
};

/// Parses and validates YAML text. `file` labels error messages; `base_dir` resolves relative paths.
SimulationInput parse(const std::string& yaml_text, const std::string& file, const std::string& base_dir = ".");

/// Reads and parses an input file.
SimulationInput parseFile(const std::string& path);

}  // namespace sphiros::input
