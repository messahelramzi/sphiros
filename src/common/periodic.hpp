/// \file
/// Periodic axes (ticket 19): the input's `boundaries.periodic`, and the device geometry the periodic
/// ghost provider and the MPI halo share: which faces a point is near, and the shifts of its images.
///
///  - A point within `reach` of the lo face of a periodic axis has an image shifted by +L along it; one
///    within reach of the hi face, by −L. A range of at least 2·reach makes the two exclusive.
///  - Where a point is near faces of several axes, every non-empty subset of those axes gives one
///    image: the face images, and the corner (edge, vertex) images where the axes meet.
#pragma once

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "common/real.hpp"
#include "common/tensors.hpp"

namespace sphiros {

/// One periodic axis: positions along `axis` (0 = x, 1 = y, 2 = z) repeat with period hi − lo.
struct PeriodicAxis {
    int axis = 0;  ///< the coordinate that is periodic
    Real lo  = 0;  ///< the low end of the range
    Real hi  = 0;  ///< the high end of the range
};

namespace detail {

/// The periodic axes as plain device data (trivially copyable, captured by value).
struct PeriodicBox {
    int count = 0;                    ///< the number of periodic axes, at most 3
    Kokkos::Array<int, 3> axis{};     ///< per periodic axis, its coordinate
    Kokkos::Array<Real, 3> lo{};      ///< per periodic axis, the low end
    Kokkos::Array<Real, 3> length{};  ///< per periodic axis, the period L = hi − lo
};
static_assert(std::is_trivially_copyable_v<PeriodicBox>, "PeriodicBox is captured by value in kernels");

/// The periodic box of `axes` in D dimensions. Throws std::invalid_argument for an axis outside
/// [0, D), an axis given twice, or hi ≤ lo.
template <int D>
PeriodicBox periodicBox(const std::vector<PeriodicAxis>& axes) {
    if (axes.size() > static_cast<std::size_t>(D))
        throw std::invalid_argument("periodic: more axes than the " + std::to_string(D) + " dimensions");
    PeriodicBox box;
    for (const PeriodicAxis& a : axes) {
        if (a.axis < 0 || a.axis >= D)
            throw std::invalid_argument("periodic: axis " + std::to_string(a.axis) + " is not one of the " +
                                        std::to_string(D) + " dimensions");
        for (int k = 0; k < box.count; ++k)
            if (box.axis[k] == a.axis)
                throw std::invalid_argument("periodic: axis " + std::to_string(a.axis) + " is given twice");
        if (!(a.hi > a.lo)) throw std::invalid_argument("periodic: axis " + std::to_string(a.axis) + " needs hi > lo");
        box.axis[box.count]   = a.axis;
        box.lo[box.count]     = a.lo;
        box.length[box.count] = a.hi - a.lo;
        ++box.count;
    }
    return box;
}

/// Per periodic axis k, +1 if x is within reach of its lo face, −1 if of its hi face, else 0.
template <int D>
KOKKOS_INLINE_FUNCTION Kokkos::Array<int, 3> nearFaces(const PeriodicBox& box, const Vec<D>& x, Real reach) {
    Kokkos::Array<int, 3> side{};
    for (int k = 0; k < box.count; ++k) {
        const Real s = x[box.axis[k]] - box.lo[k];
        side[k]      = static_cast<int>(s < reach) - static_cast<int>(box.length[k] - s < reach);
    }
    return side;
}

/// The bit mask of the periodic axes a point with these sides is near.
KOKKOS_INLINE_FUNCTION std::uint32_t nearMask(const PeriodicBox& box, const Kokkos::Array<int, 3>& side) {
    std::uint32_t mask = 0;
    for (int k = 0; k < box.count; ++k) mask |= static_cast<std::uint32_t>(side[k] != 0) << k;
    return mask;
}

/// The number of images of a point near the axes of `mask`: its non-empty subsets.
KOKKOS_INLINE_FUNCTION int imageCount(std::uint32_t mask) {
    int n = 0;
    for (int k = 0; k < 3; ++k) n += static_cast<int>((mask >> k) & 1u);
    return (1 << n) - 1;
}

/// The shift of the image for the axis subset `set` (a subset of the near mask).
template <int D>
KOKKOS_INLINE_FUNCTION Vec<D> imageShift(const PeriodicBox& box, const Kokkos::Array<int, 3>& side, std::uint32_t set) {
    Vec<D> shift{};
    for (int k = 0; k < box.count; ++k)
        shift[box.axis[k]] += static_cast<Real>((set >> k) & 1u) * static_cast<Real>(side[k]) * box.length[k];
    return shift;
}

/// x wrapped into [lo, lo + L) along every periodic axis.
template <int D>
KOKKOS_INLINE_FUNCTION Vec<D> wrap(const PeriodicBox& box, Vec<D> x) {
    for (int k = 0; k < box.count; ++k) {
        const int a = box.axis[k];
        Real r      = x[a] - box.length[k] * Kokkos::floor((x[a] - box.lo[k]) / box.length[k]);
        r -= box.length[k] * static_cast<Real>(r >= box.lo[k] + box.length[k]);  // rounding up to hi
        x[a] = r;
    }
    return x;
}

}  // namespace detail
}  // namespace sphiros
