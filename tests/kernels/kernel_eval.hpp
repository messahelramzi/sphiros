// Evaluates a kernel's three functions inside a Kokkos kernel, so the tests run on the device backend.
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <vector>

#include "common/real.hpp"

namespace sphiros::test {

/// W, F (∇W = F · r_ij) and ∂W/∂h at one (r, h).
struct KernelValues {
    Real w, f, dwdh;
};

template <class K, int D>
struct EvalKernel {
    K kernel;
    Kokkos::View<const Real*> r, h;
    Kokkos::View<Real* [3]> out;
    KOKKOS_FUNCTION void operator()(const int i) const {
        out(i, 0) = kernel.template W<D>(r(i), h(i));
        out(i, 1) = kernel.template gradWFactor<D>(r(i), h(i));
        out(i, 2) = kernel.template dWdh<D>(r(i), h(i));
    }
};

/// Kernel values of `kernel` at the points (r[i], h[i]), computed on the default execution space.
template <class K, int D>
std::vector<KernelValues> evalOnDevice(const K& kernel, const std::vector<Real>& r, const std::vector<Real>& h) {
    const std::size_t n = r.size();
    Kokkos::View<Real*> r_d("r", n), h_d("h", n);
    Kokkos::View<Real* [3]> out("out", n);
    auto r_h = Kokkos::create_mirror(r_d);
    auto h_h = Kokkos::create_mirror(h_d);
    for (std::size_t i = 0; i < n; ++i) {
        r_h(i) = r[i];
        h_h(i) = h[i];
    }
    Kokkos::deep_copy(r_d, r_h);
    Kokkos::deep_copy(h_d, h_h);
    Kokkos::parallel_for("test::evalKernel", n, EvalKernel<K, D>{kernel, r_d, h_d, out});
    auto out_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, out);
    std::vector<KernelValues> values(n);
    for (std::size_t i = 0; i < n; ++i) values[i] = {out_h(i, 0), out_h(i, 1), out_h(i, 2)};
    return values;
}

/// The same, for the default-constructed kernel.
template <class K, int D>
std::vector<KernelValues> evalOnDevice(const std::vector<Real>& r, const std::vector<Real>& h) {
    return evalOnDevice<K, D>(K{}, r, h);
}

/// Values of `kernel` at a single point.
template <class K, int D>
KernelValues evalOnDevice(const K& kernel, Real r, Real h) {
    return evalOnDevice<K, D>(kernel, std::vector<Real>{r}, std::vector<Real>{h})[0];
}

/// The same, for the default-constructed kernel.
template <class K, int D>
KernelValues evalOnDevice(Real r, Real h) {
    return evalOnDevice<K, D>(K{}, r, h);
}

}  // namespace sphiros::test
