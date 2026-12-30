/// \file
/// Host staging for VTKHDF output, temporary until PDI reads Kokkos Views:
/// persistent host mirrors, one per field, regrown with the store's capacity; a synchronous deep_copy;
/// a reorder of the Owned rows from the device layout to row-major; vectors padded to 3 components,
/// symmetric tensors to 6 (VTK order xx, yy, zz, xy, yz, xz) and the full tensor to 9.
#pragma once

#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <any>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "common/real.hpp"
#include "common/tensors.hpp"
#include "io/vtkhdf_writer.hpp"
#include "particles/field_descriptors.hpp"
#include "particles/particles.hpp"

namespace sphiros::io {

namespace detail {

/// The VTK component of each of our symmetric-tensor components: ours are D=1 (xx), D=2 (xx, yy, xy),
/// D=3 (xx, yy, zz, xy, xz, yz); VTK's six are (xx, yy, zz, xy, yz, xz).
template <int D>
constexpr std::array<int, NSym(D)> kVtkSymComponent = [] {
    if constexpr (D == 1)
        return std::array<int, 1>{0};
    else if constexpr (D == 2)
        return std::array<int, 3>{0, 1, 3};
    else
        return std::array<int, 6>{0, 1, 2, 3, 5, 4};
}();

}  // namespace detail

/// The host copies io writes from: persistent host mirrors of the selected fields, refilled from the
/// device at each write, the Owned rows in row-major order with vectors and tensors padded for VTK.
template <int D>
class VTKHDFStaging {
   public:
    /// Writes the Owned Particles of `particles` to `path`: x, global id and part_id, then `fields` in
    /// the given order (each must be Selectable and allocated). Collective over `comm`.
    void write(const Particles<D>& particles, const std::vector<FieldId>& fields, const StepInfo& info,
               const std::string& path, MPI_Comm comm) {
        for (const FieldId id : fields)
            if (descriptor(id).output != OutputFlag::Selectable)
                throw std::invalid_argument("VTKHDF output: field " + std::string(descriptor(id).name) +
                                            " is not selectable");
        writeFields(particles, fields, info, path, comm);
    }

    /// As write, for any field io can write as point data (writablePointData): a checkpoint's fields.
    void writeFields(const Particles<D>& particles, const std::vector<FieldId>& fields, const StepInfo& info,
                     const std::string& path, MPI_Comm comm) {
        const std::size_t n = particles.n_owned();
        Piece piece;
        piece.n = n;
        stage(particles.x, FieldId::x, FieldKind::Vector, n, points_);
        piece.points                         = points_.data();
        std::vector<std::int64_t>& global_id = global_id_;
        std::vector<std::int32_t>& part_id   = part_id_;
        global_id.resize(n);
        part_id.resize(n);
        {
            const auto& g = mirror(particles.global_id, FieldId::global_id);
            const auto& q = mirror(particles.part_id, FieldId::part_id);
            for (std::size_t i = 0; i < n; ++i) {
                global_id[i] = g(i);
                part_id[i]   = static_cast<std::int32_t>(q(i));
            }
        }
        piece.global_id = global_id.data();
        piece.part_id   = part_id.data();

        std::vector<std::vector<double>>& values = values_;
        values.resize(fields.size());
        for (std::size_t f = 0; f < fields.size(); ++f) {
            const FieldDescriptor& d = descriptor(fields[f]);
            if (!writablePointData(d))
                throw std::invalid_argument("VTKHDF output: field " + std::string(d.name) + " cannot be written");
            if (!particles.allocated(d.group))
                throw std::invalid_argument("VTKHDF output: field " + std::string(d.name) + " is not allocated");
            bool found = false;
            particles.forEachField([&](const FieldDescriptor& fd, const auto& view) {
                if (fd.id != d.id) return;
                using V = std::remove_cvref_t<decltype(view)>;
                if constexpr (std::is_same_v<typename V::value_type, Real>) {
                    stage(view, fd.id, fd.kind, n, values[f]);
                    found = true;
                }
            });
            if (!found) throw std::invalid_argument("VTKHDF output: field " + std::string(d.name) + " is not real");
            piece.arrays.push_back({std::string(d.name), paddedComponents(d.kind), values[f].data()});
        }
        writeVTKHDF(path, piece, info, comm);
    }

   private:
    /// The persistent host mirror of `view`, recreated only when the store's allocation changed, and
    /// refreshed by a synchronous deep_copy.
    template <class V>
    const typename V::host_mirror_type& mirror(const V& view, FieldId id) {
        using M        = typename V::host_mirror_type;
        std::any& slot = mirrors_[static_cast<std::size_t>(id)];
        M* m           = std::any_cast<M>(&slot);
        if (!m || m->extent(0) != view.extent(0)) {
            slot = Kokkos::create_mirror_view(view);
            m    = std::any_cast<M>(&slot);
        }
        Kokkos::deep_copy(*m, view);
        return *m;
    }

    /// The first n rows of a real field, row-major and padded.
    template <class V>
    void stage(const V& view, FieldId id, FieldKind kind, std::size_t n, std::vector<double>& out) {
        const auto& m = mirror(view, id);
        const int c   = paddedComponents(kind);
        out.assign(n * c, 0.0);  // keeps the capacity
        for (std::size_t i = 0; i < n; ++i) {
            double* row = out.data() + i * c;
            if constexpr (V::rank == 1) {
                row[0] = m(i);
            } else if constexpr (V::rank == 2) {
                if (kind == FieldKind::SymTensor)
                    for (int k = 0; k < NSym(D); ++k) row[detail::kVtkSymComponent<D>[k]] = m(i, k);
                else
                    for (int k = 0; k < D; ++k) row[k] = m(i, k);
            } else {
                for (int a = 0; a < D; ++a)
                    for (int b = 0; b < D; ++b) row[3 * a + b] = m(i, a, b);
            }
        }
    }

    // Persistent: the host mirrors, and the row-major buffers (resized, keeping their capacity).
    std::array<std::any, kFieldCount> mirrors_;  ///< per field, its host mirror View (empty until used)
    std::vector<double> points_;                 ///< n_owned × 3 coordinates
    std::vector<std::int64_t> global_id_;        ///< n_owned global ids
    std::vector<std::int32_t> part_id_;          ///< n_owned Part ids
    std::vector<std::vector<double>> values_;    ///< per selected field, its padded row-major values
};

}  // namespace sphiros::io
