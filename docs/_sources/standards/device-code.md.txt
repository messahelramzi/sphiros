# Device-code standards

Rules for code that runs inside Kokkos kernels, and for the extension points it calls. `/code-review`
checks changes against this file. Source: the architecture spec (`.scratch/sphiros-architecture/spec.md`
§4, §13) and the tickets *CRTP coding rules* and *SYCL commitment*.

## Rules (MUST: a review blocks on them)

| id | rule | why / source |
|---|---|---|
| DEV-01 | No virtual functions, function pointers, `std::variant`, `std::tuple` or recursion in device code. | Not portable to SYCL, CUDA or HIP (ADR 0002, ADR 0004). |
| DEV-02 | Every extension-point type and every captured table has `static_assert(std::is_trivially_copyable_v<…>)`. | They are captured by value in kernels (ADR 0002). |
| DEV-03 | No extension point launches a kernel; only the Spatial solver does. | ADR 0002. |
| DEV-04 | Kernels provide `W`, `gradWFactor` and `dWdh`; EOS types provide `eval` and `energyFromPressure` (and `thermoState` when they know T and the void fraction); material models provide `deviatoricStress` (and `deviatoricRate`, `project` when their traits say so) and `effectiveSoundSpeed`. | Spec §4.1–§4.3. |
| DEV-05 | Every kernel returns exactly 0 for r ≥ κh (W, ∇W and ∂W/∂h). | Symmetric neighbours (ADR 0008). |
| DEV-06 | CRTP base forwarders are `KOKKOS_FUNCTION`, and `Impl` methods are public. | nvcc's extended-lambda and device-call rules. |
| DEV-07 | `common` and the extension-type headers (`eos`, `kernels`, `material_models`) never include yaml-cpp or `input`; only `neighbour_search` includes ArborX; no device-side module includes `io` or `input`. | ADR 0004, ADR 0008, spec §2. |
| DEV-08 | No exceptions, RTTI or `dynamic_cast`, no `std::cout` (use `Kokkos::printf`) and no `long double` in device code; every lambda or functor capture is trivially copyable, except `Kokkos::View`s, which are designed to be captured by value. | Keeps the code SYCL-safe; good practice on CUDA and HIP. |

## Guidance (SHOULD: flagged, not blocking)

- **G-01:** use `Kokkos::create_mirror`, not `create_mirror_view`, when the mirror is written while the
  source is still in use. On host backends a mirror view aliases its source.
- **G-02:** avoid runtime branches in device code as much as possible. Write clamps and selections
  branch-free (`Kokkos::max`, `Kokkos::min`, `Kokkos::fabs`, arithmetic masks), resolve what the type
  or dimension decides at compile time (`if constexpr`, traits, templates), and keep host-side checks on
  the host. Type dispatch (`TypeTable::visit`) is the one branch the design needs; keep Particles of a
  Part contiguous so a warp seldom takes more than one arm. Bounds checks belong under
  `KOKKOS_ENABLE_DEBUG`.

## Mechanical enforcement

Review covers only what the build cannot see.

| rule | checked by |
|---|---|
| DEV-02, DEV-04 | A C++20 concept per family (`EOSType`, `KernelType`, `MaterialModelType`, …), required when a type is added to its type list; the trivially-copyable assertion is part of the concept. |
| DEV-05 | The kernel unit test templated over the kernel type list, D = 1, 2, 3. |
| DEV-07 | CMake target links (`src/CMakeLists.txt`) and the `sphiros_check_includes` build step, which runs `cmake/check_forbidden_includes.cmake` on every build and fails it on a forbidden include. The scan is needed because a Spack view puts every header on one include path. The `dev07_scan_rejects_*` tests check the scan itself. |
| DEV-01, DEV-08 | The CUDA and HIP compile-only CI jobs (every PR) and the nightly SYCL compile-only job catch part of it; review catches the rest. |

Build configuration, not a code rule: Kokkos must be built with `Kokkos_ENABLE_CUDA_CONSTEXPR=OFF`.
Configuration fails otherwise (`cmake/SPHirosKokkosChecks.cmake`), with `src/particles/toolchain_checks.hpp`
as the compile-time backstop.

## CI

| when | job | workflow |
|---|---|---|
| every PR | OpenMP build, tests, docs, coverage | `deploy.yml` (Spack environment `config/spack-ghci.yaml`) |
| every PR | CUDA and HIP compile-only | `ci-backends.yml` (Spack environments `config/spack-ci-cuda.yaml`, `config/spack-ci-hip.yaml`) |
| nightly, non-blocking | SYCL compile-only | `sycl-nightly.yml` |
| push to `main`, manual, or PR labelled `run-gpu` | GPU tests on the self-hosted runner (ephemeral, no secrets) | `gpu.yml` |
