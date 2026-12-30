/// \file
/// The single struct-of-arrays Particle store.
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "common/profiling.hpp"
#include "common/real.hpp"
#include "particles/field_descriptors.hpp"

namespace sphiros {

/// Which optional field groups to allocate; each is allocated for every Particle or for none.
struct ParticleOptions {
    bool gradient_group       = false;  ///< grad_v, sigma_dev: any Part's material model is not Inviscid.
    bool evolved_stress_group = false;  ///< s, history, s_half, dsdt: any material model has_evolved_stress.
    int n_hist_max            = 0;      ///< History variables per Particle: the largest count any model declares.
    bool thermo_group         = false;  ///< temperature, void_fraction: output selects either.
};

namespace detail {

/// The View type of a field of kind K in dimension D, as `type`.
template <int D, FieldKind K>
struct ViewFor;
/// Int fields: an integer per Particle.
template <int D>
struct ViewFor<D, FieldKind::Int> {
    using type = Kokkos::View<int*>; /**< the View type */
};
/// GlobalId fields: a 64-bit id per Particle.
template <int D>
struct ViewFor<D, FieldKind::GlobalId> {
    using type = Kokkos::View<std::int64_t*>; /**< the View type */
};
/// Scalar fields: a Real per Particle.
template <int D>
struct ViewFor<D, FieldKind::Scalar> {
    using type = Kokkos::View<Real*>; /**< the View type */
};
/// Vector fields: D components per Particle.
template <int D>
struct ViewFor<D, FieldKind::Vector> {
    using type = Kokkos::View<Real* [D]>; /**< the View type */
};
/// SymTensor fields: the NSym(D) independent components per Particle.
template <int D>
struct ViewFor<D, FieldKind::SymTensor> {
    using type = Kokkos::View<Real * [NSym(D)]>; /**< the View type */
};
/// Tensor fields: D × D components per Particle.
template <int D>
struct ViewFor<D, FieldKind::Tensor> {
    using type = Kokkos::View<Real* [D][D]>; /**< the View type */
};
/// History fields: n_hist_max history variables per Particle.
template <int D>
struct ViewFor<D, FieldKind::History> {
    using type = Kokkos::View<Real**>; /**< the View type */
};

/// A View of type V with `rows` rows; a rank-2 dynamic View (history) also gets `columns` columns.
template <class V, class Alloc>
V allocateRows(const Alloc& alloc, std::size_t rows, std::size_t columns) {
    if constexpr (V::rank_dynamic == 2)
        return V(alloc, rows, columns);
    else
        return V(alloc, rows);
}

/// Grows (or shrinks) the rows of `view` to `rows`, keeping its contents and trailing extents.
template <class V>
void resizeRows(V& view, std::size_t rows) {
    if constexpr (V::rank_dynamic == 2)
        Kokkos::resize(view, rows, view.extent(1));
    else
        Kokkos::resize(view, rows);
}

/// Kernel body of permuteRows. A functor, not a lambda: nvcc rejects an extended lambda whose first
/// capture of a variable is inside an `if constexpr` branch.
template <class V>
struct PermuteRows {
    V view;                         ///< the field, written
    V old;                          ///< a copy of its first n rows, read
    Kokkos::View<const int*> perm;  ///< row i takes old row perm(i)

    /// Writes row i.
    KOKKOS_FUNCTION void operator()(const std::size_t i) const {
        const int from = perm(i);
        if constexpr (V::rank == 1) {
            view(i) = old(from);
        } else if constexpr (V::rank == 2) {
            for (std::size_t k = 0; k < view.extent(1); ++k) view(i, k) = old(from, k);
        } else {
            for (std::size_t a = 0; a < view.extent(1); ++a)
                for (std::size_t b = 0; b < view.extent(2); ++b) view(i, a, b) = old(from, a, b);
        }
    }
};

/// view(i, ...) = old view(perm(i), ...) for i in [0, n).
template <class V>
void permuteRows(const V& view, const Kokkos::View<const int*>& perm, std::size_t n) {
    if (n == 0) return;
    const V old =
        allocateRows<V>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(view.label()) + "_permute"), n,
                        view.rank_dynamic == 2 ? view.extent(1) : 0);
    if constexpr (V::rank == 1)
        Kokkos::deep_copy(old, Kokkos::subview(view, std::make_pair(std::size_t(0), n)));
    else if constexpr (V::rank == 2)
        Kokkos::deep_copy(old, Kokkos::subview(view, std::make_pair(std::size_t(0), n), Kokkos::ALL));
    else
        Kokkos::deep_copy(old, Kokkos::subview(view, std::make_pair(std::size_t(0), n), Kokkos::ALL, Kokkos::ALL));
    Kokkos::parallel_for("sphiros::permuteRows", Kokkos::RangePolicy<>(0, n), PermuteRows<V>{view, old, perm});
}

/// Always false, for a static_assert that only fires when instantiated (a FieldId with no member).
template <FieldId>
inline constexpr bool kNoViewMember = false;

/// gid(i) = offset + i for i in [0, n).
inline void assignGlobalIds(const Kokkos::View<std::int64_t*>& gid, std::size_t n, std::int64_t offset) {
    Kokkos::parallel_for(
        "sphiros::assignGlobalIds", Kokkos::RangePolicy<>(0, n),
        KOKKOS_LAMBDA(const std::size_t i) { gid(i) = offset + static_cast<std::int64_t>(i); });
}

}  // namespace detail

/// Every field of the store, one named View each. Nothing else lives here: a static_assert in
/// Particles<D> checks that this struct holds exactly one View per entry of kFieldDescriptors.
template <int D>
struct ParticleFields {
    /// The View type of a field of kind K.
    template <FieldKind K>
    using ViewOf = typename detail::ViewFor<D, K>::type;

    // constant
    ViewOf<FieldKind::Scalar> mass;         ///< mass m (constant per Part)
    ViewOf<FieldKind::Int> part_id;         ///< the Particle's Part
    ViewOf<FieldKind::GlobalId> global_id;  ///< the permanent global id
    // evolved state
    ViewOf<FieldKind::Vector> x;         ///< position
    ViewOf<FieldKind::Vector> v;         ///< velocity
    ViewOf<FieldKind::Scalar> rho;       ///< density ρ
    ViewOf<FieldKind::Scalar> eint;      ///< specific internal energy
    ViewOf<FieldKind::SymTensor> s;      ///< deviatoric stress (evolved-stress group)
    ViewOf<FieldKind::History> history;  ///< the material model's history variables (evolved-stress group)
    // leapfrog cross-step
    ViewOf<FieldKind::Scalar> rho_half;   ///< ρ at the half step t^{n−½}
    ViewOf<FieldKind::Scalar> eint_half;  ///< eint at the half step
    ViewOf<FieldKind::Vector> v_half;     ///< v at the half step
    ViewOf<FieldKind::SymTensor> s_half;  ///< s at the half step (evolved-stress group)
    // derived per step
    ViewOf<FieldKind::Scalar> h;              ///< smoothing length h = η (m/ρ)^{1/D}
    ViewOf<FieldKind::Scalar> p;              ///< pressure, from the EOS
    ViewOf<FieldKind::Scalar> c;              ///< speed of sound, from the EOS
    ViewOf<FieldKind::Scalar> omega;          ///< the grad-h factor Ω
    ViewOf<FieldKind::Tensor> grad_v;         ///< velocity gradient, grad_v(i, a, b) = ∂v_a/∂x_b (gradient group)
    ViewOf<FieldKind::SymTensor> sigma_dev;   ///< deviatoric stress from the material model (gradient group)
    ViewOf<FieldKind::Scalar> temperature;    ///< T from the EOS, 0 where it has none (thermo group, at output)
    ViewOf<FieldKind::Scalar> void_fraction;  ///< α from the EOS, 0 where it has none (thermo group, at output)
    // rates (also Liu's previous rates)
    ViewOf<FieldKind::Vector> dvdt;     ///< dv/dt
    ViewOf<FieldKind::Scalar> drhodt;   ///< dρ/dt
    ViewOf<FieldKind::Scalar> deintdt;  ///< deint/dt
    ViewOf<FieldKind::SymTensor> dsdt;  ///< ds/dt (evolved-stress group)
};

/// One store for every Part's Particles: Owned Particles in [0, n_owned), Ghost Particles after them
/// (MPI ghosts, then mirror ghosts). Every field is a named View in the default device memory space,
/// with capacity >= size. Fields of an optional group that was not requested stay unallocated.
template <int D>
class Particles : public ParticleFields<D> {
    static_assert(D >= 1 && D <= 3, "Particles<D>: D must be 1, 2 or 3");

   public:
    /// The View type of field Id.
    template <FieldId Id>
    using ViewOf = typename detail::ViewFor<D, descriptor(Id).kind>::type;

    /// Growth factor applied when ensureCapacity() must reallocate.
    static constexpr double kGrowthFactor = 1.25;

    /// An empty store with room for `capacity` Particles; `options` selects the optional field groups.
    Particles(std::size_t capacity, ParticleOptions options) : options_(options), capacity_(capacity) {
        forEachField([&](const FieldDescriptor& field, auto& view) {
            if (!allocated(field.group)) return;
            using V = std::remove_reference_t<decltype(view)>;
            view    = detail::allocateRows<V>(std::string(field.name), capacity_,
                                              static_cast<std::size_t>(options_.n_hist_max));
        });
    }

    std::size_t n_owned() const { return n_owned_; }             ///< the number of Owned Particles
    std::size_t n_ghost() const { return n_ghost_; }             ///< the number of Ghost Particles
    std::size_t size() const { return n_owned_ + n_ghost_; }     ///< Owned plus Ghost
    std::size_t capacity() const { return capacity_; }           ///< the rows allocated per field
    const ParticleOptions& options() const { return options_; }  ///< the options it was built with

    /// Whether the fields of `group` are allocated in this store.
    bool allocated(FieldGroup group) const {
        switch (group) {
            case FieldGroup::Gradient: return options_.gradient_group;
            case FieldGroup::EvolvedStress: return options_.evolved_stress_group;
            case FieldGroup::Thermo: return options_.thermo_group;
            default: return true;
        }
    }

    /// Sets how many slots hold Owned and Ghost Particles. Throws if they exceed capacity.
    void setCounts(std::size_t n_owned, std::size_t n_ghost) {
        if (n_owned + n_ghost > capacity_)
            throw std::length_error("Particles::setCounts: n_owned + n_ghost exceeds capacity");
        n_owned_ = n_owned;
        n_ghost_ = n_ghost;
    }

    /// Ensures room for n Particles, growing every allocated field together to
    /// max(n, kGrowthFactor × capacity) and keeping their contents. Never shrinks.
    /// Host only: call at a step boundary or the start of a ghost refresh, never inside a kernel.
    void ensureCapacity(std::size_t n) {
        const ProfilingRegion region("sphiros::Particles::ensureCapacity");
        if (n <= capacity_) return;
        const auto grown = static_cast<std::size_t>(kGrowthFactor * static_cast<double>(capacity_));
        capacity_        = std::max(n, grown);
        forEachField([&](const FieldDescriptor& field, auto& view) {
            if (allocated(field.group)) detail::resizeRows(view, capacity_);
        });
    }

    /// Gives each Owned Particle its permanent int64 global id, rank_offset + local index.
    /// Called once, when the initial Particles are created.
    void assignGlobalIds(std::int64_t rank_offset) { detail::assignGlobalIds(this->global_id, n_owned_, rank_offset); }

    /// Reorders the Owned Particles: the Particle in slot perm(i) moves to slot i, every allocated field
    /// together (cross-step fields and rates included). perm must be a permutation of [0, n_owned).
    /// Ghost slots are left as they are; call at a step boundary, before the next ghost refresh.
    void permute(const Kokkos::View<const int*>& perm) {
        const ProfilingRegion region("sphiros::Particles::permute");
        if (perm.extent(0) != n_owned_)
            throw std::invalid_argument("Particles::permute: perm must have n_owned entries");
        forEachField([&](const FieldDescriptor& field, auto& view) {
            if (allocated(field.group)) detail::permuteRows(view, perm, n_owned_);
        });
    }

    /// The View of field Id.
    template <FieldId Id>
    ViewOf<Id>& field() {
        return fieldOf<Id>(*this);
    }
    /// The View of field Id (const).
    template <FieldId Id>
    const ViewOf<Id>& field() const {
        return fieldOf<Id>(*this);
    }

    /// Calls f(descriptor, view) for every field, in kFieldDescriptors order, allocated or not
    /// (allocated(descriptor.group) tells which). The host-side descriptor list.
    template <class F>
    void forEachField(F&& f) {
        visitAll(*this, f, std::make_index_sequence<kFieldCount>{});
    }
    /// forEachField on a const store.
    template <class F>
    void forEachField(F&& f) const {
        visitAll(*this, f, std::make_index_sequence<kFieldCount>{});
    }

   private:
    /// Calls f(descriptor, view) for every field I, in order.
    template <class Self, class F, std::size_t... I>
    static void visitAll(Self& self, F& f, std::index_sequence<I...>) {
        (f(kFieldDescriptors[I], fieldOf<static_cast<FieldId>(I)>(self)), ...);
    }

    /// The View of field Id, checked against its descriptor's FieldKind.
    template <FieldId Id, class Self>
    static auto& fieldOf(Self& self) {
        auto& view = memberOf<Id>(self);
        static_assert(std::is_same_v<std::remove_cvref_t<decltype(view)>, ViewOf<Id>>,
                      "field View type does not match its descriptor's FieldKind");
        return view;
    }

    /// The one place a FieldId meets its View member. A FieldId with no branch here fails to compile.
    template <FieldId Id, class Self>
    static auto& memberOf(Self& self) {
        // clang-format off
        if constexpr (Id == FieldId::mass)           return self.mass;
        else if constexpr (Id == FieldId::part_id)   return self.part_id;
        else if constexpr (Id == FieldId::global_id) return self.global_id;
        else if constexpr (Id == FieldId::x)         return self.x;
        else if constexpr (Id == FieldId::v)         return self.v;
        else if constexpr (Id == FieldId::rho)       return self.rho;
        else if constexpr (Id == FieldId::eint)      return self.eint;
        else if constexpr (Id == FieldId::s)         return self.s;
        else if constexpr (Id == FieldId::history)   return self.history;
        else if constexpr (Id == FieldId::rho_half)  return self.rho_half;
        else if constexpr (Id == FieldId::eint_half) return self.eint_half;
        else if constexpr (Id == FieldId::v_half)    return self.v_half;
        else if constexpr (Id == FieldId::s_half)    return self.s_half;
        else if constexpr (Id == FieldId::h)         return self.h;
        else if constexpr (Id == FieldId::p)         return self.p;
        else if constexpr (Id == FieldId::c)         return self.c;
        else if constexpr (Id == FieldId::omega)     return self.omega;
        else if constexpr (Id == FieldId::grad_v)    return self.grad_v;
        else if constexpr (Id == FieldId::sigma_dev) return self.sigma_dev;
        else if constexpr (Id == FieldId::temperature)   return self.temperature;
        else if constexpr (Id == FieldId::void_fraction) return self.void_fraction;
        else if constexpr (Id == FieldId::dvdt)      return self.dvdt;
        else if constexpr (Id == FieldId::drhodt)    return self.drhodt;
        else if constexpr (Id == FieldId::deintdt)   return self.deintdt;
        else if constexpr (Id == FieldId::dsdt)      return self.dsdt;
        else static_assert(detail::kNoViewMember<Id>, "FieldId has no View member");
        // clang-format on
    }

    /// The total size of one View per descriptor, for the one-member-per-field check below.
    template <std::size_t... I>
    static constexpr std::size_t descriptorViewBytes(std::index_sequence<I...>) {
        return (sizeof(ViewOf<static_cast<FieldId>(I)>) + ... + 0);
    }
    // A View member without a descriptor (or a descriptor without a member) changes this balance.
    static_assert(sizeof(ParticleFields<D>) == descriptorViewBytes(std::make_index_sequence<kFieldCount>{}),
                  "ParticleFields<D> must hold exactly one View per entry of kFieldDescriptors");

    ParticleOptions options_;   ///< the optional groups requested
    std::size_t n_owned_  = 0;  ///< the Owned Particles, slots [0, n_owned_)
    std::size_t n_ghost_  = 0;  ///< the Ghost Particles, after the Owned
    std::size_t capacity_ = 0;  ///< the rows allocated per field
};

}  // namespace sphiros
