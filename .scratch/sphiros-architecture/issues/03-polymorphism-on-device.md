# Polymorphism on device

Type: research
Status: resolved
Blocked by: 

## Question

What do Kokkos, CUDA, HIP (and SYCL) support for static and dynamic polymorphism in device code? Specifically: CRTP calls from inside `KOKKOS_LAMBDA`/`KOKKOS_CLASS_LAMBDA`; `std::variant` + `std::visit` (or `Kokkos`/`cuda::std` equivalents) in device code; virtual functions on device and Kokkos's guidance on them; capturing class members by value. Primary sources: Kokkos docs/wiki, CUDA/HIP programming guides, libcu++ docs.

## Answer

Full note: `research/polymorphism-on-device.md` on local branch `research/polymorphism-on-device` (commit b84ce68). It is never merged.

**CRTP is the only approach that works on all four backends** (OpenMP, CUDA, HIP, SYCL).

**The current EOS pattern is portable today.** A host member `PressureSoSImpl` launches its own `parallel_for` with `KOKKOS_CLASS_LAMBDA` (`[=, *this]`), and the choice is made on the host. It stays portable as long as:
- the method stays public, named and non-template, with no `auto` return (nvcc's extended-lambda rules);
- the object stays small and trivially copyable.

Its limits: one kernel per EOS, no mixing EOS types per Particle, and it can't be called from inside another kernel.

**Recommended shape**: a per-point `KOKKOS_INLINE_FUNCTION eval()` on each EOS, reached through `KOKKOS_FUNCTION` base forwarders, plus one host-side launcher.

**`std::variant`/`std::visit` on device is not portable:**
- CUDA advises against `std::` in device code.
- HIP supports only the `constexpr` parts of the standard library.
- SYCL leaves it to the implementation.
- `cuda::std::variant` needs CUDA 12.5+ and works on CUDA only.
- Kokkos has no variant.

For mixing types per Particle, use an integer tag plus a `switch` over the CRTP types.

**Virtual functions on device are out.** SYCL 2020 forbids virtual and function-pointer calls, CUDA and HIP need the object constructed on the device, and Kokkos advises against them.

**Toolchain floor**: Kokkos 5 requires C++20, NVCC 12.2+ and ROCm 6.2+.

