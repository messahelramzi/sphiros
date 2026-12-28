/// \file
/// The initial Particles of a Simulation (spec §10, ADR 0010): lattice regions, then the Particles of a
/// VTKHDF file, as Owned Particles with global ids 0..n−1. Built on the rank that creates the initial
/// Particles; the one-time partition distributes them (ADR 0009).
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "input/simulation_input.hpp"
#include "particles/particles.hpp"
#include "particles/point_cloud.hpp"

namespace sphiros::input {

namespace detail {

/// Adds to o the field groups and history size the material model with tag `tag` needs.
template <class... Ms, std::size_t... Is>
void addMaterialNeeds(TypeList<Ms...>, std::index_sequence<Is...>, int tag, ParticleOptions& o) {
    (void)((tag == static_cast<int>(Is) &&
            (o.gradient_group |= !std::is_same_v<Ms, Inviscid>,
             o.evolved_stress_group |= Ms::has_evolved_stress, o.n_hist_max = std::max(o.n_hist_max, Ms::n_hist),
             true)) ||
           ...);
}

/// Whether the EOS type with tag `tag` knows T and α (hasThermoState).
template <class... Es, std::size_t... Is>
bool eosHasThermoState(TypeList<Es...>, std::index_sequence<Is...>, int tag) {
    return ((tag == static_cast<int>(Is) && hasThermoState<Es>()) || ...);
}

/// Cells of a lattice region along each axis (input validated that each is a whole number).
inline std::vector<std::size_t> latticeCells(const LatticeRegion& r) {
    std::vector<std::size_t> cells;
    for (std::size_t k = 0; k < r.lo.size(); ++k)
        cells.push_back(static_cast<std::size_t>(std::llround((r.hi[k] - r.lo[k]) / r.spacing)));
    return cells;
}

/// The number of Particles of a lattice region.
inline std::size_t latticeCount(const LatticeRegion& r) {
    std::size_t n = 1;
    for (const std::size_t c : latticeCells(r)) n *= c;
    return n;
}

}  // namespace detail

/// Optional field groups the Parts' material models need (spec §3), and the thermo group when the
/// output selects temperature or void_fraction and some Part's EOS knows them (WaterPhaseChange):
/// never allocated to hold zeros. The output writer leaves the two fields out otherwise.
inline ParticleOptions particleOptions(const SimulationInput& in) {
    ParticleOptions o;
    for (const auto& part : in.parts)
        detail::addMaterialNeeds(MaterialModelTypes{}, std::make_index_sequence<MaterialModelTypes::size>{},
                                 part.material_model.tag, o);
    bool thermo_selected = false, thermo_known = false;
    if (in.output)
        for (const FieldId id : in.output->fields) thermo_selected |= descriptor(id).group == FieldGroup::Thermo;
    for (const auto& part : in.parts)
        thermo_known |= detail::eosHasThermoState(EOSTypes{}, std::make_index_sequence<EOSTypes::size>{}, part.eos.tag);
    o.thermo_group = thermo_selected && thermo_known;
    return o;
}

/// Builds the initial Particles from the lattice regions and, when the input names one, the file
/// (`file` must then be the PointCloud read from in.file_source->path). Throws InputError when the file
/// does not match the input: a missing array, an unmapped Part id, or coordinates outside dimension D.
template <int D>
Particles<D> buildParticles(const SimulationInput& in, const PointCloud* file) {
    if (in.simulation.dimension != D)
        throw InputError(in.file + ": simulation: dimension: is " + std::to_string(in.simulation.dimension) +
                         ", but Particles<" + std::to_string(D) + "> was requested");
    if (in.file_source.has_value() != (file != nullptr))
        throw InputError(in.file + ": particles.file: the point cloud must be given exactly when the input names a file");

    const std::string where = in.file + ": particles.file: " + (in.file_source ? in.file_source->path : "") + ": ";
    // A point-data array with `components` values per point (v may also have D).
    const auto array = [&](const std::string& name, int components, bool required) -> const PointCloud::Array* {
        const auto it = file->point_data.find(name);
        if (it == file->point_data.end()) {
            if (required) throw InputError(where + "no point-data array '" + name + "'");
            return nullptr;
        }
        const int got = it->second.components;
        if (got != components && !(components == 3 && got == D))
            throw InputError(where + "point-data array '" + name + "' has " + std::to_string(got) +
                             " components, expected " + std::to_string(components));
        return &it->second;
    };

    std::size_t n = 0;
    for (const auto& r : in.lattice) n += detail::latticeCount(r);
    const PointCloud::Array *part_ids = nullptr, *rho = nullptr, *u = nullptr, *v = nullptr;
    if (file) {
        part_ids = array(in.file_source->part_field, 1, true);
        rho      = array("rho", 1, true);
        u        = array("u", 1, true);
        v        = array("v", 3, false);
        n += file->size();
    }

    Particles<D> particles(n, particleOptions(in));
    particles.setCounts(n, 0);
    auto mass = Kokkos::create_mirror(particles.mass);
    auto part = Kokkos::create_mirror(particles.part_id);
    auto x    = Kokkos::create_mirror(particles.x);
    auto vel  = Kokkos::create_mirror(particles.v);
    auto dens = Kokkos::create_mirror(particles.rho);
    auto ener = Kokkos::create_mirror(particles.u);

    std::size_t i = 0;
    for (const auto& r : in.lattice) {
        const auto cells     = detail::latticeCells(r);
        const std::size_t nr = detail::latticeCount(r);
        Real volume          = 1;
        for (int k = 0; k < D; ++k) volume *= r.spacing;
        for (std::size_t c = 0; c < nr; ++c, ++i) {
            std::size_t rest = c;  // axis 0 varies fastest
            for (int k = 0; k < D; ++k) {
                x(i, k) = r.lo[k] + (static_cast<Real>(rest % cells[k]) + Real(0.5)) * r.spacing;
                rest /= cells[k];
                vel(i, k) = r.v[k];
            }
            mass(i) = r.rho * volume;
            part(i) = r.part_id;
            dens(i) = r.rho;
            ener(i) = r.u;
        }
    }

    for (std::size_t j = 0; file && j < file->size(); ++j, ++i) {
        const std::string at = " at point " + std::to_string(j);
        const double id_value = part_ids->values[j];
        const bool integral   = std::isfinite(id_value) && std::abs(id_value) < 9.0e15 && id_value == std::floor(id_value);
        const auto id         = integral ? static_cast<std::int64_t>(id_value) : std::int64_t{-1};
        const auto mapped     = in.file_source->part_map.find(id);
        if (!integral || mapped == in.file_source->part_map.end())
            throw InputError(where + in.file_source->part_field + " = " +
                             (integral ? std::to_string(id) : std::to_string(id_value)) + at +
                             " has no entry in part_map");
        for (int k = D; k < 3; ++k)
            if (file->points[3 * j + k] != 0)
                throw InputError(where + "coordinate " + std::to_string(k) + at + " is not 0 in a " +
                                 std::to_string(D) + "D simulation");
        if (!(rho->values[j] > 0)) throw InputError(where + "rho" + at + " is not positive");
        if (!std::isfinite(u->values[j])) throw InputError(where + "u" + at + " is not finite");
        for (int k = D; v && k < v->components; ++k)
            if (v->values[static_cast<std::size_t>(v->components) * j + k] != 0)
                throw InputError(where + "v component " + std::to_string(k) + at + " is not 0 in a " +
                                 std::to_string(D) + "D simulation");
        for (int k = 0; k < D; ++k) {
            x(i, k)   = file->points[3 * j + k];
            vel(i, k) = v ? v->values[static_cast<std::size_t>(v->components) * j + k] : Real(0);
        }
        mass(i) = mapped->second.mass;
        part(i) = mapped->second.part_id;
        dens(i) = rho->values[j];
        ener(i) = u->values[j];
    }

    Kokkos::deep_copy(particles.mass, mass);
    Kokkos::deep_copy(particles.part_id, part);
    Kokkos::deep_copy(particles.x, x);
    Kokkos::deep_copy(particles.v, vel);
    Kokkos::deep_copy(particles.rho, dens);
    Kokkos::deep_copy(particles.u, ener);
    particles.assignGlobalIds(0);
    return particles;
}

}  // namespace sphiros::input
