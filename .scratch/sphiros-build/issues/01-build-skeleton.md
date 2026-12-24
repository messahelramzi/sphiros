# CMake skeleton, toolchain checks and CI

Type: build
Status: open
Blocked by: 
Assignee: Ramzi MESSAHEL

## Goal

Create the per-module CMake targets and the CI matrix the rest of the build plugs into.

Spec: [spec.md](../../sphiros-architecture/spec.md) §2, §13.

## Scope

- One CMake target per module in spec §2 (`particles`, `eos`, `material_models`, `kernels`, `neighbour_search`, `ghosts`, `spatial_solvers`, `time_integrators`, `io`, `input`, `driver`), with the dependency rules expressed as target links (DEV-07).
- `find_package` minimums from spec §13: Kokkos 5.2, ArborX 2.1, PDI 1.13, HDF5 1.10.7 parallel, yaml-cpp 0.8, CLI11 2.7, CMake 3.25.2.
- Configure-time `FATAL_ERROR` when `kokkos_check(OPTIONS CUDA_CONSTEXPR)` is ON, plus the `#ifdef`/`#error` backstop.
- CMake options `SPHIROS_DIMENSIONS`, `SPHIROS_KERNELS` (and per-type instance capacity) declared, even if the lists hold one entry for now.
- `config/spack-ghci.yaml` pins the set A versions (spec §13) and adds PDI + plugins.
- CI workflows: every PR runs the OpenMP build + tests, CUDA compile-only and HIP compile-only (`rocm/dev-ubuntu-24.04`). A nightly, non-blocking SYCL compile-only job. A GPU workflow triggered only by push to `main`, manual dispatch or the `run-gpu` label.
- `docs/standards/device-code.md` with DEV-01…DEV-08 and G-01 (content in the architecture ticket *CRTP coding rules*), linked from `CONTRIBUTING.md`.

## Acceptance criteria

- [x] A build with an empty `src/` target tree configures and compiles on OpenMP locally.
- [ ] A Kokkos configured with `CUDA_CONSTEXPR=ON` makes configure fail with a message naming the option. (Failure path and `#error` backstop tested; the `kokkos_check` lookup itself is not yet run against a `CUDA_CONSTEXPR=ON` Kokkos.)
- [x] A header in `eos` that includes yaml-cpp or ArborX fails to compile. (Fails the build through the `sphiros_check_includes` step.)
- [ ] All three PR CI jobs are green; the nightly SYCL job exists (may be red, must not block).

## Out of scope

- Do not touch `spack.yaml` at the repo root (its deletion is the user's pending change).
