# Toolchain and dependency pins

Type: grilling
Status: open
Blocked by: 21

## Question

Using *Toolchain and dependency compatibility*, decide the pinned versions and minimum compilers for the build spec. Also decide:
- the supported-version policy (pinned exact versions or minimums);
- the CI matrix: hosted OpenMP plus CUDA compile-only, the self-hosted GPU runner, HIP compile-only, and the nightly non-blocking SYCL compile-only job (*SYCL commitment*);
- the configure-time check that `Kokkos_ENABLE_CUDA_CONSTEXPR` is OFF.
