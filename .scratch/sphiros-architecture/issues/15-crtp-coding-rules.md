# CRTP coding rules

Type: grilling
Status: resolved
Blocked by: 
Assignee: Ramzi MESSAHEL

## Question

Which rules for CRTP extension points should `/code-review` enforce as standards? Candidates carried over from *Polymorphism on device* and *CRTP dispatch granularity*:
- base forwarders marked `KOKKOS_FUNCTION`;
- public `Impl` methods;
- `static_assert(std::is_trivially_copyable_v<…>)` on every extension-point type and on captured tables;
- no virtuals, function pointers, `std::variant` or recursion in device code;
- `Kokkos_ENABLE_CUDA_CONSTEXPR` kept OFF;
- no kernel launch inside an extension point;
- `create_mirror` instead of `create_mirror_view` wherever the mirror is written while the source is still needed;
- no `std::tuple` or `std::variant` in the generated type-list dispatch (ADR 0004);
- extension-type headers never include yaml-cpp or any `input` header (ADR 0004);
- every kernel provides `W`, `gradWFactor` and `dWdh`, and every EOS provides `eval` and `energyFromPressure` (*Kernel and smoothing-length interface*);
- every kernel returns exactly 0 for r ≥ κh (ADR 0008);
- physics functors never include ArborX headers; only `neighbour_search` does (ADR 0008).

Which of these are rules, which are guidance, where do they live (CONTRIBUTING.md or a review standards file), and which can be checked mechanically (clang-tidy, static_assert, a CI build on CUDA)?

## Answer

Resolved by grilling on 2026-12-24. No ADR was written, because these rules are easy to change. The standards file is build work; its content is below, ready to copy.

**Location.** `docs/standards/device-code.md`, linked from `CONTRIBUTING.md`. Rules are numbered `DEV-NN`, each with a one-line rationale and its ADR, and `/code-review` checks against this file.

**Rules (MUST; a review blocks on them).**

| id | rule | why / source |
|---|---|---|
| DEV-01 | No virtual functions, function pointers, `std::variant`, `std::tuple` or recursion in device code. | Not portable to SYCL, CUDA or HIP (*Polymorphism on device*, ADR 0002, ADR 0004). |
| DEV-02 | Every extension-point type and every captured table has `static_assert(std::is_trivially_copyable_v<…>)`. | They are captured by value in kernels (ADR 0002). |
| DEV-03 | No extension point launches a kernel; only the Spatial solver does. | ADR 0002. |
| DEV-04 | Kernels provide `W`, `gradWFactor` and `dWdh`; EOS types provide `eval` and `energyFromPressure`. | *Kernel and smoothing-length interface*. |
| DEV-05 | Every kernel returns exactly 0 for r ≥ κh. | Symmetric neighbours (ADR 0008). |
| DEV-06 | CRTP base forwarders are `KOKKOS_FUNCTION`, and `Impl` methods are public. | nvcc's extended-lambda and device-call rules (*Polymorphism on device*). |
| DEV-07 | Extension-type headers never include yaml-cpp or `input`; only `neighbour_search` includes ArborX. | ADR 0004, ADR 0008. |

**Guidance (SHOULD; flagged, not blocking).**
- G-01: use `create_mirror`, not `create_mirror_view`, when the mirror is written while the source is still in use. On host backends a mirror view aliases its source; this was hit in the *CRTP dispatch granularity* prototype.

**Mechanical enforcement.** Review covers only what the compiler cannot see.
- **DEV-02 and DEV-04:** a C++20 concept per family (`EOSType`, `KernelType`, `MaterialModelType`, …), required when a type is added to its type list (ADR 0004). The trivially-copyable `static_assert` is part of the concept.
- **DEV-05 and kernel correctness:** a unit test templated over the kernel type list, for D = 1, 2, 3. It checks that W, ∇W and ∂W/∂h are 0 at and beyond κh, that ∫W = 1, and that `dWdh` matches a finite difference.
- **DEV-07:** CMake target dependencies. The `eos`, `kernels` and `material_models` targets link neither yaml-cpp nor ArborX, so a forbidden include fails to compile.
- **DEV-01:** a CUDA build catches part of it; review catches the rest.
- **`Kokkos_ENABLE_CUDA_CONSTEXPR` OFF** is build configuration, not a code rule. A check at CMake configure time reads `KokkosCore_config.h` and fails if it is ON. See the toolchain-pins fog.

**CI.**
- GitHub-hosted runners (`ubuntu-24.04`, no GPU) run the OpenMP build and tests, plus a **CUDA compile-only** job.
- GPU test suites (neighbour search, the CUDA 1D check, validation on GPU) run on a **self-hosted GPU runner**. Until that runner exists, a documented script runs them by hand.

## Addendum (from *SYCL commitment*)

| rule | statement | why |
|---|---|---|
| DEV-08 | No exceptions, RTTI or `dynamic_cast`, no `std::cout` (use `Kokkos::printf`) and no `long double` in device code; every lambda or functor capture is trivially copyable. | Keeps the code SYCL-safe (*SYCL commitment*); also good practice on CUDA and HIP. |

Enforcement: the nightly, non-blocking SYCL compile-only CI job catches what review misses.

## Addendum (from *Toolchain and dependency pins*)

CI also runs a **HIP compile-only** job on every PR (in a `rocm/dev-ubuntu-24.04` container). The self-hosted GPU runner is triggered only by a push to `main`, by manual dispatch, or by a PR labelled `run-gpu`, never by plain `pull_request`. It is ephemeral and holds no secrets. A configure-time `FATAL_ERROR` rejects a Kokkos built with `CUDA_CONSTEXPR` ON.
