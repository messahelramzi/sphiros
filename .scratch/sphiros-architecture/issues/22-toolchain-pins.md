# Toolchain and dependency pins

Type: grilling
Status: open
Blocked by: 21

## Question

Using *Toolchain and dependency compatibility*, decide the pinned versions and minimum compilers for the build spec. Also decide:
- the supported-version policy (pinned exact versions or minimums);
- the CI matrix: hosted OpenMP plus CUDA compile-only, the self-hosted GPU runner, HIP compile-only, and the nightly non-blocking SYCL compile-only job (*SYCL commitment*);
- the configure-time check that `Kokkos_ENABLE_CUDA_CONSTEXPR` is OFF.

Input from *Toolchain and dependency compatibility*: candidate set A (Kokkos 5.2.2, ArborX 2.1, PDI 1.13.0, HDF5 1.14.6) is the one tested end to end; Kokkos 5.3.1 is OpenMP-verified only and not in Spack. Also decide how the self-hosted GPU runner is triggered, which depends on whether the repository is public.
