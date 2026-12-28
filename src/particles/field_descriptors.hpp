/// \file
/// Host-side field descriptors of the Particle store (spec §3, ADR 0003). They drive the halo
/// exchange, output and restart, so none of those modules hard-codes field names.
#pragma once

#include <array>
#include <cstddef>
#include <string_view>

#include "common/tensors.hpp"

namespace sphiros {

/// Every field has exactly one class (spec §3).
enum class FieldClass {
    Constant,   ///< m, part_id, global id: set once.
    Evolved,    ///< x, v, rho, u (+ s, history): advanced by the time integrator.
    CrossStep,  ///< Leapfrog half-step values, kept across steps, owned slots only.
    Derived,    ///< Recomputed every step from the evolved state.
    Rate,       ///< Time derivatives of the Owned Particles, kept as Liu's previous rates. Only dsdt is
                ///< also written on ghost slots (spec §6.3 stage 7, read by pass B); it is never carried in a halo.
};

/// Where the ghost refresh carries a field (spec §6.3 stages 3 and 6).
enum class HaloPoint { None, One, Two };

/// Whether output may write a field: Always (x, global id, part_id, spec §11), when selected, or never.
enum class OutputFlag { Never, Selectable, Always };

/// The optional groups are allocated for every Particle or for none (spec §3).
enum class FieldGroup {
    Core,           ///< Always allocated.
    Gradient,       ///< grad_v, sigma_dev: when any Part's material model is not Inviscid.
    EvolvedStress,  ///< s, history, s_half, dsdt: when any material model has_evolved_stress.
    Thermo,         ///< temperature, void_fraction: when output selects either; filled just before a write.
};

/// Shape and element type of a field's View (see Particles<D>::ViewFor).
enum class FieldKind {
    Int,        ///< View<int*>
    GlobalId,   ///< View<std::int64_t*>
    Scalar,     ///< View<Real*>
    Vector,     ///< View<Real*[D]>
    SymTensor,  ///< View<Real*[NSym(D)]>
    Tensor,     ///< View<Real*[D][D]>, the full velocity gradient
    History,    ///< View<Real**>(n, n_hist_max)
};

/// One entry per field, in a fixed order; FieldId indexes kFieldDescriptors.
enum class FieldId {
    mass, part_id, global_id,
    x, v, rho, u, s, history,
    rho_half, u_half, v_half, s_half,
    h, p, c, omega, grad_v, sigma_dev, temperature, void_fraction,
    dvdt, drhodt, dudt, dsdt,
    Count
};

/// What the code knows about one Particle field: the single source for allocation, halo exchange,
/// output and checkpoints.
struct FieldDescriptor {
    FieldId id;              ///< the field
    std::string_view name;   ///< Also the View label and the output/input key.
    FieldClass field_class;  ///< constant, evolved, cross-step, derived or rate
    FieldKind kind;          ///< scalar, vector, symmetric or full tensor, integer
    FieldGroup group;        ///< the group that decides whether it is allocated
    HaloPoint halo;          ///< the halo point that copies it to ghosts, if any
    OutputFlag output;       ///< whether output may select it
};

/// Checkpoints hold every constant, evolved and cross-step field and the previous rates (spec §11).
constexpr bool inCheckpoint(FieldClass field_class) { return field_class != FieldClass::Derived; }

/// The number of fields.
inline constexpr std::size_t kFieldCount = static_cast<std::size_t>(FieldId::Count);

/// Every field's descriptor, indexed by FieldId.
// clang-format off
inline constexpr std::array<FieldDescriptor, kFieldCount> kFieldDescriptors{{
    // id                   name         class                  kind                  group                     halo            output
    {FieldId::mass,      "mass",      FieldClass::Constant,  FieldKind::Scalar,    FieldGroup::Core,          HaloPoint::One,  OutputFlag::Selectable},
    {FieldId::part_id,   "part_id",   FieldClass::Constant,  FieldKind::Int,       FieldGroup::Core,          HaloPoint::One,  OutputFlag::Always},
    {FieldId::global_id, "global_id", FieldClass::Constant,  FieldKind::GlobalId,  FieldGroup::Core,          HaloPoint::One,  OutputFlag::Always},
    {FieldId::x,         "x",         FieldClass::Evolved,   FieldKind::Vector,    FieldGroup::Core,          HaloPoint::One,  OutputFlag::Always},
    {FieldId::v,         "v",         FieldClass::Evolved,   FieldKind::Vector,    FieldGroup::Core,          HaloPoint::One,  OutputFlag::Selectable},
    {FieldId::rho,       "rho",       FieldClass::Evolved,   FieldKind::Scalar,    FieldGroup::Core,          HaloPoint::One,  OutputFlag::Selectable},
    {FieldId::u,         "u",         FieldClass::Evolved,   FieldKind::Scalar,    FieldGroup::Core,          HaloPoint::One,  OutputFlag::Selectable},
    {FieldId::s,         "s",         FieldClass::Evolved,   FieldKind::SymTensor, FieldGroup::EvolvedStress, HaloPoint::One,  OutputFlag::Selectable},
    {FieldId::history,   "history",   FieldClass::Evolved,   FieldKind::History,   FieldGroup::EvolvedStress, HaloPoint::One,  OutputFlag::Never},
    {FieldId::rho_half,  "rho_half",  FieldClass::CrossStep, FieldKind::Scalar,    FieldGroup::Core,          HaloPoint::None, OutputFlag::Never},
    {FieldId::u_half,    "u_half",    FieldClass::CrossStep, FieldKind::Scalar,    FieldGroup::Core,          HaloPoint::None, OutputFlag::Never},
    {FieldId::v_half,    "v_half",    FieldClass::CrossStep, FieldKind::Vector,    FieldGroup::Core,          HaloPoint::None, OutputFlag::Never},
    {FieldId::s_half,    "s_half",    FieldClass::CrossStep, FieldKind::SymTensor, FieldGroup::EvolvedStress, HaloPoint::None, OutputFlag::Never},
    {FieldId::h,         "h",         FieldClass::Derived,   FieldKind::Scalar,    FieldGroup::Core,          HaloPoint::One,  OutputFlag::Selectable},
    {FieldId::p,         "p",         FieldClass::Derived,   FieldKind::Scalar,    FieldGroup::Core,          HaloPoint::One,  OutputFlag::Selectable},
    {FieldId::c,         "c",         FieldClass::Derived,   FieldKind::Scalar,    FieldGroup::Core,          HaloPoint::One,  OutputFlag::Selectable},
    {FieldId::omega,     "omega",     FieldClass::Derived,   FieldKind::Scalar,    FieldGroup::Core,          HaloPoint::Two,  OutputFlag::Selectable},
    {FieldId::grad_v,    "grad_v",    FieldClass::Derived,   FieldKind::Tensor,    FieldGroup::Gradient,      HaloPoint::Two,  OutputFlag::Selectable},
    {FieldId::sigma_dev, "sigma_dev", FieldClass::Derived,   FieldKind::SymTensor, FieldGroup::Gradient,      HaloPoint::None, OutputFlag::Selectable},
    {FieldId::temperature,   "temperature",   FieldClass::Derived, FieldKind::Scalar, FieldGroup::Thermo, HaloPoint::None, OutputFlag::Selectable},
    {FieldId::void_fraction, "void_fraction", FieldClass::Derived, FieldKind::Scalar, FieldGroup::Thermo, HaloPoint::None, OutputFlag::Selectable},
    {FieldId::dvdt,      "dvdt",      FieldClass::Rate,      FieldKind::Vector,    FieldGroup::Core,          HaloPoint::None, OutputFlag::Selectable},
    {FieldId::drhodt,    "drhodt",    FieldClass::Rate,      FieldKind::Scalar,    FieldGroup::Core,          HaloPoint::None, OutputFlag::Selectable},
    {FieldId::dudt,      "dudt",      FieldClass::Rate,      FieldKind::Scalar,    FieldGroup::Core,          HaloPoint::None, OutputFlag::Selectable},
    {FieldId::dsdt,      "dsdt",      FieldClass::Rate,      FieldKind::SymTensor, FieldGroup::EvolvedStress, HaloPoint::None, OutputFlag::Selectable},
}};
// clang-format on

/// The descriptor of a field.
constexpr const FieldDescriptor& descriptor(FieldId id) { return kFieldDescriptors[static_cast<std::size_t>(id)]; }

/// The descriptor array is indexed by FieldId: every id appears once, in enum order.
constexpr bool descriptorsIndexedById() {
    for (std::size_t i = 0; i < kFieldCount; ++i)
        if (static_cast<std::size_t>(kFieldDescriptors[i].id) != i) return false;
    return true;
}
static_assert(descriptorsIndexedById(), "kFieldDescriptors must list every FieldId once, in enum order");

}  // namespace sphiros
