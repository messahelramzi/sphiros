# Toolchain and dependency compatibility

Type: research
Status: resolved
Blocked by: 20
Assignee: Ramzi MESSAHEL

## Question

Which versions of Kokkos, ArborX, PDI (plus decl_hdf5 and mpi plugins), HDF5, yaml-cpp, CLI11, pybind11/meshio and MPI are mutually compatible for C++20 on the OpenMP, CUDA and HIP backends plus SYCL **compile support only** (*SYCL commitment*: the minimum oneAPI version for the chosen Kokkos, and whether that Kokkos and ArborX compile for `spir64`; no SYCL runtime questions)? Gather:
- **Scope (set by the user):** only Kokkos ≥ 5.0 and ArborX ≥ 2.1 are candidates. For each Kokkos 5.x release and each ArborX release ≥ 2.1: which pairs build together (ArborX's `find_package(Kokkos …)` bound, CI matrix, release notes), and the first ArborX release that supports Kokkos 5 if 2.1 does not. This machine has Kokkos 5.1.1 and 5.2.2, and pacman uses Kokkos 5.x;
- the minimum NVCC and ROCm for each Kokkos;
- `Kokkos_ENABLE_CUDA_CONSTEXPR` behaviour;
- whether Spack can concretise the set (`config/spack-ghci.yaml`);
- the status of PDI's Kokkos support (PR #1022);
- what a self-hosted GPU GitHub runner needs.

## Answer

Researched on 2026-12-24 in the main session, after the background subagent was stopped. Full findings with sources: `research/toolchain-compatibility.md` on the throwaway branch `research/toolchain-compatibility` (commit `c36a9e9`, worktree `/home/rawg/workspace/sphiros-research-toolchain`, not pushed).

- **ArborX 2.1 works with every Kokkos 5.x tested.** ArborX only requires Kokkos ≥ 4.5 with no upper bound, and Kokkos's config accepts any newer version. The symmetric-search prototype (custom predicate, BVH, pure callback) compiled warning-free and matched brute force with:
  - ArborX 2.1 + Kokkos 5.1.1 (OpenMP);
  - ArborX 2.1 + Kokkos 5.2.2 (CUDA 13.5 on the RTX 3080);
  - ArborX 2.1 + Kokkos 5.3.1 (OpenMP, built in the scratchpad);
  - the ArborX master snapshot + Kokkos 5.1.1 and 5.3.1.
- **Upstream CI coverage.** ArborX 2.1's own CI tests only Kokkos 4.5/4.6 (plus Kokkos `develop` nightly). ArborX master's CI tests Kokkos 5.2.2.
- **Kokkos 5.x minimums** (same in 5.0–5.3): C++20, CMake 3.22 (3.25.2 for C++20 CUDA), GCC 10.4 (≥ 11.1 for major 11), Clang 14 (15 for CUDA), NVCC 12.2, ROCm 6.2, oneAPI 2024.2.1. Kokkos 5.3 removes the legacy View and the remaining Kokkos-4 deprecated code; ArborX 2.1 is unaffected on the tested path.
- **Relaxed constexpr.** `Kokkos_ENABLE_CUDA_CONSTEXPR` defaults ON only for Clang-CUDA. All local installs have it OFF, and ArborX 2.1 + Kokkos 5.2.2 CUDA builds and runs without `--expt-relaxed-constexpr`. Check it at configure time with `kokkos_check(OPTIONS CUDA_CONSTEXPR …)`, or with an `#ifdef` + `#error`.
- **ADL still finds the custom predicate.** ArborX 2.1 moved `intersects` into the `ArborX` namespace, but still calls it unqualified, so ADR 0008 stands.
- **PDI 1.13.0** is in the configured Spack repo. Its `decl_hdf5` plugin needs HDF5 1.10.7–2.x, parallel when MPI is on. Use `pdi ~python`. PDI's Kokkos support (PR #1022) is still open, so ADR 0007's host staging stands.
- **Other libraries.** yaml-cpp 0.8/0.9, CLI11 2.7.2 and pybind11 3.x are available, with no C++20 issue.
- **Spack.** A dry `spack spec` of Kokkos 5.2.2 + ArborX 2.1 + PDI 1.13.0 (+ decl_hdf5, mpi) + HDF5 1.14 +mpi + yaml-cpp 0.8 + CLI11 2.7 concretised without error. Kokkos 5.3.x is not yet in the Spack recipe. `config/spack-ghci.yaml` lacks PDI and doesn't pin Kokkos or ArborX.
- **Candidate sets:**
  - **A (tested now):** Kokkos 5.2.2, ArborX 2.1, PDI 1.13.0, HDF5 1.14.6, OpenMPI 5.0.x, yaml-cpp 0.8.0, CLI11 2.7.2, pybind11 3.0.x;
  - **B (newest):** set A with Kokkos 5.3.1, OpenMP-verified only and not in Spack.
- **Open risks:**
  - `DistributedTree` with the custom predicate is not compiled against Kokkos 5;
  - HIP and SYCL builds are not verified (no ROCm or oneAPI here);
  - repository visibility (public or private) decides how the self-hosted GPU runner may be used, since self-hosted runners on public repos run fork-PR code.
