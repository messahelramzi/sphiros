# Toolchain and dependency pins

Type: grilling
Status: resolved
Blocked by: 21
Assignee: Ramzi MESSAHEL

## Question

Using *Toolchain and dependency compatibility*, decide the pinned versions and minimum compilers for the build spec. Also decide:
- the supported-version policy (pinned exact versions or minimums);
- the CI matrix: hosted OpenMP plus CUDA compile-only, the self-hosted GPU runner, HIP compile-only, and the nightly non-blocking SYCL compile-only job (*SYCL commitment*);
- the configure-time check that `Kokkos_ENABLE_CUDA_CONSTEXPR` is OFF.

Input from *Toolchain and dependency compatibility*: candidate set A (Kokkos 5.2.2, ArborX 2.1, PDI 1.13.0, HDF5 1.14.6) is the one tested end to end; Kokkos 5.3.1 is OpenMP-verified only and not in Spack. Also decide how the self-hosted GPU runner is triggered, which depends on whether the repository is public.

## Answer

Resolved by grilling on 2026-12-24, from *Toolchain and dependency compatibility*. No ADR was written: pins are easy to change.

- **Policy.** CMake declares minimum versions (`find_package(... <min>)`). CI builds **one exact pinned set** from the Spack environment `config/spack-ghci.yaml`. No advertised minimum is ever lower than a version CI has tested.
- **Pinned set (set A):**
  - Kokkos 5.2.2 (`cxxstd=20`) and ArborX 2.1;
  - PDI 1.13.0 `~python`, with `pdiplugin-decl-hdf5 +mpi` and `pdiplugin-mpi`;
  - HDF5 1.14.6 `+mpi +shared` and OpenMPI 5.0.x;
  - yaml-cpp 0.8.0, CLI11 2.7.2 and pybind11 3.0.x (for meshio).

  The Spack environment gains PDI and its plugins, and pins Kokkos and ArborX.
- **CMake minimums:** Kokkos 5.2, ArborX 2.1, PDI 1.13, HDF5 1.10.7 (parallel build), yaml-cpp 0.8, CLI11 2.7, CMake 3.25.2. Kokkos 5.0 is not advertised because it was never built.
- **Compiler floors** (documented, the Kokkos 5 floors): GCC 11.1 (stricter than Kokkos's 10.4), Clang 15, NVCC 12.2, ROCm 6.2, oneAPI 2024.2.1. CI tests current compilers instead: GCC 13 (`ubuntu-24.04`), CUDA 13.x, ROCm 6.2+, current oneAPI.
- **Relaxed constexpr.** CMake stops with `FATAL_ERROR` at configure time if `kokkos_check(OPTIONS CUDA_CONSTEXPR)` finds it ON (Clang-CUDA defaults it ON). A static `#ifdef KOKKOS_ENABLE_CUDA_CONSTEXPR` + `#error` is the backstop.
- **CI matrix:**
  - every PR, hosted: the OpenMP build and tests, CUDA compile-only, and **HIP compile-only** in a `rocm/dev-ubuntu-24.04` container (HIP is a required backend);
  - nightly, non-blocking: SYCL compile-only (*SYCL commitment*);
  - self-hosted GPU runner: the GPU test suites, triggered **only** by a push to `main`, by manual dispatch, or by a PR a maintainer labels `run-gpu`, never by plain `pull_request`. The runner is ephemeral and holds no secrets. This is safe whether the repository is public or private.
- **Upgrades.** Kokkos 5.3 (set B) is adopted only once Spack packages it and the CI matrix passes. Minimums are raised only when there is a reason to.
- **Acceptance check.** The first ticket that builds the MPI halo must compile and test `DistributedTree` with the custom `SymmetricSphere` predicate against the pinned Kokkos. It is the one combination not yet compiled.
