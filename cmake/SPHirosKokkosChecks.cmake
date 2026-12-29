# Configure-time checks on the Kokkos installation (spec §13, ticket *Toolchain and dependency pins*).

# Fails when relaxed constexpr is enabled. Clang-CUDA turns Kokkos_ENABLE_CUDA_CONSTEXPR ON by default;
# SPHIROS device code must not rely on calling host constexpr functions from device code.
# `enabled` is the result of kokkos_check(OPTIONS CUDA_CONSTEXPR ...); split out so it can be tested.
function(sphiros_fail_if_cuda_constexpr enabled)
  if(enabled)
    message(FATAL_ERROR
      "Kokkos was built with Kokkos_ENABLE_CUDA_CONSTEXPR=ON (relaxed constexpr). SPHIROS requires it OFF: "
      "rebuild Kokkos with -DKokkos_ENABLE_CUDA_CONSTEXPR=OFF (Spack: kokkos ~cuda_constexpr).")
  endif()
endfunction()

function(sphiros_check_kokkos)
  kokkos_check(OPTIONS CUDA_CONSTEXPR RETURN_VALUE _sphiros_cuda_constexpr)
  sphiros_fail_if_cuda_constexpr(${_sphiros_cuda_constexpr})
  if(Kokkos_CXX_STANDARD AND Kokkos_CXX_STANDARD LESS 20)
    message(FATAL_ERROR "Kokkos was built with C++${Kokkos_CXX_STANDARD}; SPHIROS requires C++20")
  endif()
endfunction()
