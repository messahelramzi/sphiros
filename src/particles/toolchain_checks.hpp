/// \file
/// Compile-time backstop for the configure-time Kokkos checks (cmake/SPHirosKokkosChecks.cmake).
#pragma once

#include <Kokkos_Macros.hpp>

#if defined(KOKKOS_ENABLE_CUDA_CONSTEXPR)
#error "SPHiros requires Kokkos built with Kokkos_ENABLE_CUDA_CONSTEXPR=OFF (relaxed constexpr is not allowed)."
#endif

#if __cplusplus < 202002L
#error "SPHiros requires C++20."
#endif
