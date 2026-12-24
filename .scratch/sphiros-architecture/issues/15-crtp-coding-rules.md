# CRTP coding rules

Type: grilling
Status: open
Blocked by: 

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
