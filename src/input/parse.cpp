/// \file
/// Strict YAML parsing of the input schema. Unknown keys, missing required
/// keys, unknown type names and dangling references are errors naming the file, the entry and the key.
/// Extension types are parsed generically from their `name` and `params` declarations.
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "common/plane_pair.hpp"
#include "input/simulation_input.hpp"
#include "kernels/kernel_types.hpp"

namespace sphiros::input {
namespace {

// ---- formatting -------------------------------------------------------------------------------------

/// x in the shortest form that reads back exactly, for error messages.
std::string fmt(Real x) {
    std::array<char, 32> buf{};
    const auto [end, ec] = std::to_chars(buf.data(), buf.data() + buf.size(), x);
    return ec == std::errc{} ? std::string(buf.data(), end) : std::to_string(x);
}

/// The items separated by commas, for error messages.
std::string join(const std::vector<std::string>& items) {
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) out += (i ? ", " : "") + items[i];
    return out;
}

/// CamelCase type name → snake_case input name (CubicSpline → cubic_spline).
std::string snakeCase(const std::string& name) {
    std::string out;
    for (std::size_t i = 0; i < name.size(); ++i) {
        const char ch = name[i];
        if (std::isupper(static_cast<unsigned char>(ch))) {
            if (i > 0) out += '_';
            out += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        } else {
            out += ch;
        }
    }
    return out;
}

// ---- the parser -------------------------------------------------------------------------------------

/// Reads one input file; every error goes through fail() so it names the file, the entry and the key.
class Parser {
   public:
    /// `file` labels the error messages; `base_dir` resolves relative paths.
    Parser(std::string file, std::string base_dir) : file_(std::move(file)), base_dir_(std::move(base_dir)) {}

    /// Parses and validates the whole document.
    SimulationInput run(const YAML::Node& root);

   private:
    std::string file_;                                 ///< the label of every error message
    std::string base_dir_;                             ///< the directory relative paths are resolved against
    int dim_ = 0;                                      ///< D, once `simulation` is parsed
    std::map<std::string, TypeRef> eos_by_name_;       ///< the `eos` instances by name
    std::map<std::string, TypeRef> material_by_name_;  ///< the `material_models` instances by name
    std::map<std::string, int> part_by_name_;          ///< the Parts' ids by name

    /// Throws InputError "<file>: <entry>: <key>: <what>" (empty parts left out).
    [[noreturn]] void fail(const std::string& entry, const std::string& key, const std::string& what) const {
        std::string msg = file_ + ": ";
        if (!entry.empty()) msg += entry + ": ";
        if (!key.empty()) msg += key + ": ";
        throw InputError(msg + what);
    }

    // -- structure --
    /// Fails unless n is a map.
    void requireMap(const YAML::Node& n, const std::string& entry) const {
        if (!n.IsMap()) fail(entry, "", "expected a map");
    }
    /// parent[key], which must exist and be a list.
    const YAML::Node requireSeq(const YAML::Node& parent, const std::string& entry, const std::string& key) const {
        const YAML::Node n = parent[key];
        if (!n) fail(entry, key, "missing required key");
        if (!n.IsSequence()) fail(entry, key, "expected a list");
        return n;
    }
    /// Fails on any key of n that is not in `allowed` (n must be a map).
    void checkKeys(const YAML::Node& n, const std::string& entry, const std::vector<std::string>& allowed,
                   const char* what = "unknown key") const {
        requireMap(n, entry);
        for (const auto& kv : n) {
            const auto key = kv.first.as<std::string>();
            if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
                fail(entry, key, std::string(what) + " (expected one of: " + join(allowed) + ")");
        }
    }
    /// parent[key], which must exist.
    const YAML::Node require(const YAML::Node& parent, const std::string& entry, const std::string& key) const {
        const YAML::Node n = parent[key];
        if (!n) fail(entry, key, "missing required key");
        return n;
    }

    // -- scalars --
    /// n as a number.
    Real realOf(const YAML::Node& n, const std::string& entry, const std::string& key) const {
        if (!n.IsScalar()) fail(entry, key, "expected a number");
        try {
            return n.as<Real>();
        } catch (const YAML::Exception&) {
            fail(entry, key, "expected a number, got '" + n.Scalar() + "'");
        }
    }
    /// The required number parent[key].
    Real real(const YAML::Node& parent, const std::string& entry, const std::string& key) const {
        return realOf(require(parent, entry, key), entry, key);
    }
    /// The required number parent[key], which must be > 0.
    Real positive(const YAML::Node& parent, const std::string& entry, const std::string& key) const {
        const Real x = real(parent, entry, key);
        if (!(x > 0)) fail(entry, key, "must be positive, got " + fmt(x));
        return x;
    }
    /// n as an integer.
    std::int64_t integerOf(const YAML::Node& n, const std::string& entry, const std::string& key) const {
        try {
            return n.as<std::int64_t>();
        } catch (const YAML::Exception&) {
            fail(entry, key,
                 "expected an integer, got '" + (n.IsScalar() ? n.Scalar() : std::string("<not a scalar>")) + "'");
        }
    }
    /// The required integer parent[key], which must be >= 1.
    std::int64_t positiveInteger(const YAML::Node& parent, const std::string& entry, const std::string& key) const {
        const std::int64_t x = integerOf(require(parent, entry, key), entry, key);
        if (x < 1) fail(entry, key, "must be at least 1, got " + std::to_string(x));
        return x;
    }
    /// The required string parent[key].
    std::string string(const YAML::Node& parent, const std::string& entry, const std::string& key) const {
        const YAML::Node n = require(parent, entry, key);
        if (!n.IsScalar()) fail(entry, key, "expected a string");
        return n.Scalar();
    }
    /// n as true or false.
    bool boolean(const YAML::Node& n, const std::string& entry, const std::string& key) const {
        try {
            return n.as<bool>();
        } catch (const YAML::Exception&) {
            fail(entry, key, "expected true or false, got '" + (n.IsScalar() ? n.Scalar() : std::string()) + "'");
        }
    }
    /// parent[key] as one of `options`, or `fallback` when the key is absent (required if none).
    template <class E>
    E choice(const YAML::Node& parent, const std::string& entry, const std::string& key,
             const std::vector<std::pair<std::string, E>>& options, std::optional<E> fallback) const {
        if (!parent[key]) {
            if (fallback) return *fallback;
            fail(entry, key, "missing required key");
        }
        const std::string value = string(parent, entry, key);
        std::vector<std::string> names;
        for (const auto& [name, e] : options) {
            if (name == value) return e;
            names.push_back(name);
        }
        fail(entry, key, "unknown value '" + value + "' (known: " + join(names) + ")");
    }

    /// A D-component vector.
    std::vector<Real> vectorOf(const YAML::Node& n, const std::string& entry, const std::string& key) const {
        if (!n.IsSequence()) fail(entry, key, "expected a list of " + std::to_string(dim_) + " numbers");
        if (static_cast<int>(n.size()) != dim_)
            fail(entry, key,
                 "expected " + std::to_string(dim_) + (dim_ == 1 ? " component" : " components") + " (dimension " +
                     std::to_string(dim_) + "), got " + std::to_string(n.size()));
        std::vector<Real> v;
        for (const auto& x : n) v.push_back(realOf(x, entry, key));
        return v;
    }
    /// The required D-component vector parent[key].
    std::vector<Real> vector(const YAML::Node& parent, const std::string& entry, const std::string& key) const {
        return vectorOf(require(parent, entry, key), entry, key);
    }

    // -- extension types --
    /// Adds an instance of type T, its parameters read from n (defaults filled in), to the table.
    template <class T, class Table>
    TypeRef addInstance(Table& table, const YAML::Node& n, const std::string& entry) const {
        std::vector<std::string> allowed{"name", "type"};
        for (const auto& p : T::params) allowed.emplace_back(p.name);
        checkKeys(n, entry, allowed);
        const auto values = readParams<T>(n, entry);
        try {
            return table.add(T(values));
        } catch (const std::length_error& e) {
            fail(entry, "type", e.what());
        }
    }
    /// The parameter values of type T read from n, in its `params` order, defaults filled in.
    template <class T>
    std::array<Real, T::params.size()> readParams(const YAML::Node& n, const std::string& entry) const {
        std::array<Real, T::params.size()> values{};
        std::size_t i = 0;  // range-for: a type may declare no parameters
        for (const auto& p : T::params) {
            if (n[p.name]) {
                values[i] = realOf(n[p.name], entry, p.name);
                if (values[i] < p.minimum)
                    fail(entry, p.name, "must be at least " + fmt(p.minimum) + ", got " + fmt(values[i]));
            } else if (p.has_default)
                values[i] = p.default_value;
            else
                fail(entry, p.name, "missing required parameter");
            ++i;
        }
        return values;
    }
    /// Builds the instance named by `type` from the family's type list.
    template <class Table, class... Ts>
    TypeRef addTyped(Table& table, TypeList<Ts...>, const YAML::Node& n, const std::string& entry,
                     const std::string& family) const {
        const std::string type = string(n, entry, "type");
        std::optional<TypeRef> ref;
        (void)((type == Ts::name && (ref = addInstance<Ts>(table, n, entry), true)) || ...);
        if (!ref)
            fail(entry, "type", "unknown " + family + " type '" + type + "' (known: " + join({Ts::name...}) + ")");
        return *ref;
    }
    /// Parses the list `section` (`eos` or `material_models`) into the table and by_name.
    template <class Table, class List>
    void parseInstances(Table& table, List list, const YAML::Node& root, const std::string& section,
                        const std::string& family, std::map<std::string, TypeRef>& by_name) {
        const YAML::Node seq = requireSeq(root, "", section);
        for (std::size_t i = 0; i < seq.size(); ++i) {
            const YAML::Node n = seq[i];
            std::string entry  = section + "[" + std::to_string(i) + "]";
            requireMap(n, entry);
            const std::string name = string(n, entry, "name");
            entry += " '" + name + "'";
            if (by_name.count(name)) fail(entry, "name", "duplicate " + family + " name");
            by_name[name] = addTyped(table, list, n, entry, family);
        }
    }

    /// The index in the kernel list of the kernel whose snake_case name is `value`.
    template <class... Ks>
    int kernelIndex(TypeList<Ks...>, const std::string& value, const std::string& entry) const {
        const std::vector<std::string> names{snakeCase(Ks::name)...};
        for (std::size_t i = 0; i < names.size(); ++i)
            if (names[i] == value) return static_cast<int>(i);
        fail(entry, "type", "unknown kernel '" + value + "' (known: " + join(names) + ")");
    }
    /// `keys` and the parameter names of kernel `index`.
    template <class... Ks>
    static std::vector<std::string> withKernelParams(std::vector<std::string> keys, TypeList<Ks...>, int index) {
        int i = 0;
        (void)((i++ == index && ([&] { for (const auto& p : Ks::params) keys.emplace_back(p.name); }(), true)) || ...);
        return keys;
    }
    /// The default smoothing-length factor η of kernel `index`.
    template <class... Ks>
    static Real kernelDefaultEta(TypeList<Ks...>, int index) {
        Real eta = 0;
        int i    = 0;
        (void)((i++ == index && (eta = Ks::default_eta, true)) || ...);
        return eta;
    }
    /// The parameter values of kernel `index` read from n, defaults filled in.
    template <class... Ks>
    std::vector<Real> kernelParams(TypeList<Ks...>, int index, const YAML::Node& n, const std::string& entry) const {
        std::vector<Real> values;
        int i = 0;
        (void)((i++ == index && ([&] {
                    const auto read = readParams<Ks>(n, entry);
                    values.assign(read.begin(), read.end());
                }(), true)) ||
               ...);
        return values;
    }

    // -- sections --
    /// `simulation`: name, dimension, units.
    void parseSimulation(const YAML::Node& root, SimulationInput& s);
    /// `parts`, after `eos` and `material_models`.
    void parseParts(const YAML::Node& root, SimulationInput& s);
    /// `particles`: lattice regions or a VTKHDF file.
    void parseParticles(const YAML::Node& root, SimulationInput& s);
    /// One lattice region.
    LatticeRegion parseLattice(const YAML::Node& n, const std::string& entry) const;
    /// `particles.file`.
    FileSource parseFile(const YAML::Node& n, const std::string& entry) const;
    /// `solver`.
    void parseSolver(const YAML::Node& root, SimulationInput& s) const;
    /// `time_integration`.
    void parseTime(const YAML::Node& root, SimulationInput& s) const;
    /// `boundaries`.
    void parseBoundaries(const YAML::Node& root, SimulationInput& s) const;
    /// The `every` of output or checkpoint.
    Every parseEvery(const YAML::Node& parent, const std::string& entry) const;
    /// `output`.
    void parseOutput(const YAML::Node& root, SimulationInput& s) const;
    /// `checkpoint`.
    void parseCheckpoint(const YAML::Node& root, SimulationInput& s) const;
    /// The id of the Part named by n.
    int partId(const YAML::Node& n, const std::string& entry, const std::string& key) const;
};

/// The top-level sections an input file may hold.
const std::vector<std::string> kSections{"simulation", "eos",       "material_models",  "parts",
                                         "particles",  "solver",    "time_integration", "boundaries",
                                         "output",     "checkpoint"};

SimulationInput Parser::run(const YAML::Node& root) {
    if (!root.IsMap()) fail("", "", "expected a map of sections");
    checkKeys(root, "", kSections, "unknown section");
    SimulationInput s;
    s.file = file_;
    parseSimulation(root, s);
    parseInstances(s.eos, EOSTypes{}, root, "eos", "EOS", eos_by_name_);
    parseInstances(s.material_models, MaterialModelTypes{}, root, "material_models", "material-model",
                   material_by_name_);
    parseParts(root, s);
    parseParticles(root, s);
    parseSolver(root, s);
    parseTime(root, s);
    parseBoundaries(root, s);
    parseOutput(root, s);
    parseCheckpoint(root, s);
    return s;
}

void Parser::parseSimulation(const YAML::Node& root, SimulationInput& s) {
    const YAML::Node n = require(root, "", "simulation");
    checkKeys(n, "simulation", {"name", "dimension", "units"});
    s.simulation.name    = string(n, "simulation", "name");
    const std::int64_t d = integerOf(require(n, "simulation", "dimension"), "simulation", "dimension");
    if (d < 1 || d > 3) fail("simulation", "dimension", "must be 1, 2 or 3, got " + std::to_string(d));
    s.simulation.dimension = dim_ = static_cast<int>(d);
    if (n["units"]) s.simulation.units = string(n, "simulation", "units");
}

void Parser::parseParts(const YAML::Node& root, SimulationInput& s) {
    const YAML::Node seq = requireSeq(root, "", "parts");
    if (seq.size() == 0) fail("", "parts", "at least one Part is required");
    for (std::size_t i = 0; i < seq.size(); ++i) {
        const YAML::Node n = seq[i];
        std::string entry  = "parts[" + std::to_string(i) + "]";
        requireMap(n, entry);
        PartInfo part;
        part.name = string(n, entry, "name");
        entry += " '" + part.name + "'";
        checkKeys(n, entry, {"name", "eos", "material_model"});
        if (part_by_name_.count(part.name)) fail(entry, "name", "duplicate Part name");
        part.eos_name            = string(n, entry, "eos");
        part.material_model_name = string(n, entry, "material_model");
        const auto eos           = eos_by_name_.find(part.eos_name);
        if (eos == eos_by_name_.end()) fail(entry, "eos", "no EOS named '" + part.eos_name + "'");
        const auto mm = material_by_name_.find(part.material_model_name);
        if (mm == material_by_name_.end())
            fail(entry, "material_model", "no material model named '" + part.material_model_name + "'");
        part.eos                 = eos->second;
        part.material_model      = mm->second;
        part_by_name_[part.name] = static_cast<int>(s.parts.size());
        s.parts.push_back(part);
    }
}

int Parser::partId(const YAML::Node& n, const std::string& entry, const std::string& key) const {
    const std::string name = string(n, entry, key);
    const auto it          = part_by_name_.find(name);
    if (it == part_by_name_.end()) fail(entry, key, "no Part named '" + name + "'");
    return it->second;
}

void Parser::parseParticles(const YAML::Node& root, SimulationInput& s) {
    const YAML::Node n = require(root, "", "particles");
    checkKeys(n, "particles", {"lattice", "file"});
    if (!n["lattice"] && !n["file"]) fail("particles", "", "give lattice, file or both");
    if (n["lattice"]) {
        const YAML::Node seq = requireSeq(n, "particles", "lattice");
        for (std::size_t i = 0; i < seq.size(); ++i)
            s.lattice.push_back(parseLattice(seq[i], "particles.lattice[" + std::to_string(i) + "]"));
    }
    if (n["file"]) s.file_source = parseFile(n["file"], "particles.file");
}

LatticeRegion Parser::parseLattice(const YAML::Node& n, const std::string& entry) const {
    checkKeys(n, entry, {"part", "box", "spacing", "state"});
    LatticeRegion r;
    r.part_id            = partId(n, entry, "part");
    const YAML::Node box = require(n, entry, "box");
    if (!box.IsSequence() || box.size() != 2) fail(entry, "box", "expected [[lo...], [hi...]]");
    r.lo      = vectorOf(box[0], entry, "box");
    r.hi      = vectorOf(box[1], entry, "box");
    r.spacing = positive(n, entry, "spacing");
    for (int k = 0; k < dim_; ++k) {
        const Real length = r.hi[k] - r.lo[k];
        if (!(length > 0)) fail(entry, "box", "hi must exceed lo along axis " + std::to_string(k));
        const Real cells = length / r.spacing;
        if (std::abs(cells - std::round(cells)) > 1.0e-9 * std::max(Real(1), cells))
            fail(entry, "spacing",
                 "the box length " + fmt(length) + " along axis " + std::to_string(k) +
                     " is not a whole number of spacings " + fmt(r.spacing));
    }
    const YAML::Node state = require(n, entry, "state");
    // Density and internal energy: the EOS computes the pressure (no pressure in input).
    checkKeys(state, entry + ".state", {"rho", "eint", "v"});
    r.rho  = positive(state, entry + ".state", "rho");
    r.eint = real(state, entry + ".state", "eint");
    if (!std::isfinite(r.eint)) fail(entry + ".state", "eint", "is not finite");
    r.v = state["v"] ? vector(state, entry + ".state", "v") : std::vector<Real>(dim_, Real(0));
    return r;
}

FileSource Parser::parseFile(const YAML::Node& n, const std::string& entry) const {
    checkKeys(n, entry, {"path", "part_field", "part_map"});
    FileSource f;
    const std::filesystem::path path = string(n, entry, "path");
    f.path = path.is_absolute() ? path.string() : (std::filesystem::path(base_dir_) / path).lexically_normal().string();
    f.part_field         = string(n, entry, "part_field");
    const YAML::Node map = require(n, entry, "part_map");
    requireMap(map, entry + ".part_map");
    for (const auto& kv : map) {
        const std::int64_t id = integerOf(kv.first, entry + ".part_map", kv.first.Scalar());
        const std::string sub = entry + ".part_map[" + std::to_string(id) + "]";
        checkKeys(kv.second, sub, {"part", "mass"});
        if (f.part_map.count(id)) fail(entry + ".part_map", std::to_string(id), "duplicate file Part id");
        const FilePart fp{partId(kv.second, sub, "part"), positive(kv.second, sub, "mass")};
        for (const auto& [other_id, other] : f.part_map)  // the mass is constant per Part
            if (other.part_id == fp.part_id && other.mass != fp.mass)
                fail(sub, "mass",
                     "differs from the mass of file id " + std::to_string(other_id) + " for the same Part");
        f.part_map[id] = fp;
    }
    if (f.part_map.empty()) fail(entry, "part_map", "at least one entry is required");
    return f;
}

void Parser::parseSolver(const YAML::Node& root, SimulationInput& s) const {
    const YAML::Node n = require(root, "", "solver");
    checkKeys(n, "solver", {"formulation", "discretisation", "kernel", "dissipation", "initial_density"});
    (void)choice<int>(n, "solver", "formulation", {{"compressible", 0}}, 0);
    s.solver.discretisation = choice<Discretisation>(n, "solver", "discretisation",
                                                     {{"number_density", Discretisation::number_density},
                                                      {"mass", Discretisation::mass},
                                                      {"volume", Discretisation::volume}},
                                                     Discretisation::number_density);

    const YAML::Node kernel = require(n, "solver", "kernel");
    requireMap(kernel, "solver.kernel");
    s.solver.kernel = kernelIndex(KernelTypes{}, string(kernel, "solver.kernel", "type"), "solver.kernel");
    // type, eta and the chosen kernel's own parameters.
    checkKeys(kernel, "solver.kernel", withKernelParams({"type", "eta"}, KernelTypes{}, s.solver.kernel));
    s.solver.kernel_params = kernelParams(KernelTypes{}, s.solver.kernel, kernel, "solver.kernel");
    s.solver.eta =
        kernel["eta"] ? positive(kernel, "solver.kernel", "eta") : kernelDefaultEta(KernelTypes{}, s.solver.kernel);

    if (const YAML::Node d = n["dissipation"]) {
        const std::string e = "solver.dissipation";
        checkKeys(d, e,
                  {"alpha_rho", "beta_rho", "alpha_v", "beta_v", "alpha_eint", "beta_eint", "conductivity_across_parts",
                   "viscosity"});
        auto& c = s.solver.dissipation;
        for (auto [key, field] : std::initializer_list<std::pair<const char*, Real*>>{{"alpha_rho", &c.alpha_rho},
                                                                                      {"beta_rho", &c.beta_rho},
                                                                                      {"alpha_v", &c.alpha_v},
                                                                                      {"beta_v", &c.beta_v},
                                                                                      {"alpha_eint", &c.alpha_eint},
                                                                                      {"beta_eint", &c.beta_eint}}) {
            if (d[key]) *field = realOf(d[key], e, key);
        }
        if (d["conductivity_across_parts"])
            c.conductivity_across_parts = boolean(d["conductivity_across_parts"], e, "conductivity_across_parts");
        c.viscosity = choice<Viscosity>(d, e, "viscosity", {{"radial", Viscosity::radial}, {"full", Viscosity::full}},
                                        c.viscosity);  // the default lives in Dissipation
    }

    if (const YAML::Node d = n["initial_density"]) {
        const std::string e = "solver.initial_density";
        requireMap(d, e);
        auto& init  = s.solver.initial_density;
        init.method = choice<InitialDensityMethod>(
            d, e, "method", {{"none", InitialDensityMethod::none}, {"summation", InitialDensityMethod::summation}},
            std::nullopt);
        if (init.method == InitialDensityMethod::none) {
            checkKeys(d, e, {"method"});
        } else {
            checkKeys(d, e, {"method", "shepard", "tolerance", "max_iterations"});
            if (d["shepard"]) init.shepard = boolean(d["shepard"], e, "shepard");
            if (d["tolerance"]) init.tolerance = positive(d, e, "tolerance");
            if (d["max_iterations"]) init.max_iterations = static_cast<int>(positiveInteger(d, e, "max_iterations"));
        }
    }
}

void Parser::parseTime(const YAML::Node& root, SimulationInput& s) const {
    const std::string e = "time_integration";
    const YAML::Node n  = require(root, "", e);
    checkKeys(n, e, {"scheme", "dt", "cfl", "end_time", "max_steps", "dt_min"});
    s.time.scheme   = choice<Integrator>(n, e, "scheme", {{"leapfrog", Integrator::leapfrog}}, Integrator::leapfrog);
    s.time.end_time = positive(n, e, "end_time");
    if (n["dt"].IsDefined() == n["cfl"].IsDefined()) fail(e, "", "give exactly one of dt and cfl");
    if (n["dt"]) s.time.dt = positive(n, e, "dt");
    if (n["cfl"]) s.time.cfl = positive(n, e, "cfl");
    if (n["max_steps"]) s.time.max_steps = positiveInteger(n, e, "max_steps");
    if (n["dt_min"]) s.time.dt_min = positive(n, e, "dt_min");
}

void Parser::parseBoundaries(const YAML::Node& root, SimulationInput& s) const {
    const YAML::Node n = root["boundaries"];
    if (!n) return;
    checkKeys(n, "boundaries", {"mirror_planes", "periodic"});
    static const char* const kAxis[] = {"x", "y", "z"};
    if (n["periodic"]) {
        const YAML::Node seq = requireSeq(n, "boundaries", "periodic");
        for (std::size_t i = 0; i < seq.size(); ++i) {
            const std::string e = "boundaries.periodic[" + std::to_string(i) + "]";
            checkKeys(seq[i], e, {"axis", "range"});
            PeriodicAxis a;
            a.axis = choice<int>(seq[i], e, "axis", {{"x", 0}, {"y", 1}, {"z", 2}}, std::nullopt);
            if (a.axis >= dim_)
                fail(e, "axis",
                     std::string("axis ") + kAxis[a.axis] + " is not one of the " + std::to_string(dim_) +
                         " dimensions");
            for (const PeriodicAxis& b : s.periodic)
                if (b.axis == a.axis) fail(e, "axis", std::string("axis ") + kAxis[a.axis] + " is periodic twice");
            const YAML::Node range = require(seq[i], e, "range");
            if (!range.IsSequence() || range.size() != 2) fail(e, "range", "expected [lo, hi]");
            a.lo = realOf(range[0], e, "range");
            a.hi = realOf(range[1], e, "range");
            if (!(a.hi > a.lo)) fail(e, "range", "hi must exceed lo");
            s.periodic.push_back(a);
        }
    }
    if (!n["mirror_planes"]) return;
    const YAML::Node seq = requireSeq(n, "boundaries", "mirror_planes");
    for (std::size_t i = 0; i < seq.size(); ++i) {
        const std::string e = "boundaries.mirror_planes[" + std::to_string(i) + "]";
        checkKeys(seq[i], e, {"point", "normal", "type", "velocity"});
        MirrorPlane plane;
        plane.point  = vector(seq[i], e, "point");
        plane.normal = vector(seq[i], e, "normal");
        Real norm2   = 0;
        for (const Real c : plane.normal) norm2 += c * c;
        if (!(norm2 > 0)) fail(e, "normal", "must be non-zero");
        for (Real& c : plane.normal) c /= std::sqrt(norm2);
        plane.type = choice<MirrorType>(seq[i], e, "type", {{"slip", MirrorType::slip}, {"stick", MirrorType::stick}},
                                        std::nullopt);
        plane.velocity.assign(static_cast<std::size_t>(dim_), 0);
        if (seq[i]["velocity"]) {
            if (plane.type != MirrorType::stick) fail(e, "velocity", "only a stick plane takes a velocity");
            plane.velocity   = vector(seq[i], e, "velocity");
            Real normal_part = 0, size = 0;
            for (std::size_t k = 0; k < plane.normal.size(); ++k) {
                normal_part += plane.velocity[k] * plane.normal[k];
                size += plane.velocity[k] * plane.velocity[k];
            }
            if (std::abs(normal_part) > 1e-12 * std::max(Real(1), std::sqrt(size)))
                fail(e, "velocity", "must be tangential to the plane");
        }
        for (const PeriodicAxis& a : s.periodic)
            if (std::abs(plane.normal[a.axis]) > 1e-12)
                fail(e, "normal", std::string("crosses the periodic axis ") + kAxis[a.axis]);
        // Mirror images need pairwise orthogonal or parallel planes; normals are unit here.
        for (std::size_t j = 0; j < s.mirror_planes.size(); ++j) {
            Real c = 0;
            for (std::size_t k = 0; k < plane.normal.size(); ++k) c += plane.normal[k] * s.mirror_planes[j].normal[k];
            if (planePair(c) == PlanePair::oblique)
                fail(e, "normal", "neither orthogonal nor parallel to mirror_planes[" + std::to_string(j) + "]");
        }
        s.mirror_planes.push_back(plane);
    }
}

Every Parser::parseEvery(const YAML::Node& parent, const std::string& entry) const {
    const YAML::Node n = require(parent, entry, "every");
    checkKeys(n, entry + ".every", {"steps", "time"});
    if (n["steps"].IsDefined() == n["time"].IsDefined()) fail(entry, "every", "give exactly one of steps and time");
    Every every;
    if (n["steps"]) every.steps = positiveInteger(n, entry + ".every", "steps");
    if (n["time"]) every.time = positive(n, entry + ".every", "time");
    return every;
}

void Parser::parseOutput(const YAML::Node& root, SimulationInput& s) const {
    const YAML::Node n = root["output"];
    if (!n) return;
    checkKeys(n, "output", {"prefix", "every", "fields"});
    OutputConfig out;
    out.prefix = string(n, "output", "prefix");
    out.every  = parseEvery(n, "output");
    if (n["fields"]) {
        const YAML::Node seq = requireSeq(n, "output", "fields");
        for (const auto& f : seq) {
            if (!f.IsScalar()) fail("output", "fields", "expected a list of field names");
            const std::string name = f.Scalar();
            const auto d           = std::find_if(kFieldDescriptors.begin(), kFieldDescriptors.end(),
                                                  [&](const FieldDescriptor& fd) { return name == fd.name; });
            if (d == kFieldDescriptors.end() || d->output == OutputFlag::Never)
                fail("output", "fields", "unknown output field '" + name + "'");
            out.fields.push_back(d->id);
        }
    } else {
        // Default: every selectable evolved and derived field of the core group.
        for (const auto& fd : kFieldDescriptors)
            if ((fd.field_class == FieldClass::Evolved || fd.field_class == FieldClass::Derived) &&
                fd.output == OutputFlag::Selectable && fd.group == FieldGroup::Core)
                out.fields.push_back(fd.id);
    }
    s.output = out;
}

void Parser::parseCheckpoint(const YAML::Node& root, SimulationInput& s) const {
    const YAML::Node n = root["checkpoint"];
    if (!n) return;
    checkKeys(n, "checkpoint", {"prefix", "every", "keep"});
    CheckpointConfig chk;
    chk.prefix = string(n, "checkpoint", "prefix");
    chk.every  = parseEvery(n, "checkpoint");
    if (n["keep"]) chk.keep = static_cast<int>(positiveInteger(n, "checkpoint", "keep"));
    s.checkpoint = chk;
}

}  // namespace

SimulationInput parse(const std::string& yaml_text, const std::string& file, const std::string& base_dir) {
    YAML::Node root;
    try {
        root = YAML::Load(yaml_text);
    } catch (const YAML::ParserException& e) {
        throw InputError(file + ": invalid YAML: " + e.msg + " (line " + std::to_string(e.mark.line + 1) + ", column " +
                         std::to_string(e.mark.column + 1) + ")");
    }
    return Parser(file, base_dir).run(root);
}

SimulationInput parseFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw InputError(path + ": cannot open the input file");
    std::stringstream text;
    text << in.rdbuf();
    const auto dir = std::filesystem::path(path).parent_path();
    return parse(text.str(), path, dir.empty() ? std::string(".") : dir.string());
}

}  // namespace sphiros::input
