# SYCL commitment

Type: grilling
Status: resolved
Blocked by: 
Assignee: Ramzi MESSAHEL

## Question

Is SYCL a required backend, a nice-to-have that constrains the code now, or dropped? The map's standing constraint says nice-to-have. If it stays, virtual functions, function pointers, recursion and any variant are permanently excluded from kernels (DEV-01 already enforces this). Decide also:
- whether a SYCL compile-only CI job is needed;
- whether ArborX, Kokkos and PDI versions must support SYCL (feeds *Toolchain and dependency pins*).

## Answer

Resolved by grilling on 2026-12-24. No ADR was written: the commitment is easy to strengthen later.

- **SYCL-safe, not supported.** The code must stay portable to SYCL, but no SYCL build is promised and nothing runs on an Intel GPU. OpenMP, CUDA and HIP remain the required backends. Dropping SYCL would save almost nothing, since the CRTP, no-virtuals and tag + `switch` rules already apply.
- **New rule DEV-08**, extending DEV-01 (which already covers virtuals, function pointers and recursion): device code uses no exceptions, RTTI or `dynamic_cast`, no `std::cout` (use `Kokkos::printf`) and no `long double`, and every lambda or functor capture is trivially copyable. The EOS table captured by value with fixed-capacity arrays (ADR 0002) already complies.
- **CI.** A **nightly, non-blocking** SYCL compile-only job: oneAPI `icpx` on a hosted `ubuntu-24.04` runner, Kokkos built with SYCL for generic `spir64`, then SPHiros and its unit tests compiled but not run. It catches what the rules can't, such as a `std::` function with no device version. It is not run per PR, because the oneAPI install is large and slow.
- **Dependency research** checks only that the chosen Kokkos and ArborX versions compile with SYCL, plus the minimum oneAPI version for that Kokkos. SYCL runtime behaviour, GPU-aware MPI with SYCL and Intel GPU performance are out of scope.
