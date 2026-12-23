# Extension points are per-point device functions; the EOS stage is one tag + switch kernel over all Particles

Status: accepted

Every CRTP extension point (EOS, kernel, material model, external force) exposes only per-point or per-pair `KOKKOS_FUNCTION` methods, such as an EOS's `eval(ρ, u) → {p, c}`. No extension point launches a kernel. Only the Spatial solver launches kernels. This keeps each physics formula in one place, and the same code can be called from any kernel, including the ArborX pair callbacks of ADR 0001.

The EOS stage is **one kernel over all Particles**. It reads each Particle's EOS id and dispatches with a tag + `switch` over a compile-time list of EOS types. The EOS table is **captured by value**: one fixed-capacity `Kokkos::Array` per EOS type, so types may have different parameter counts. Large data, such as a tabulated EOS, sits in View members inside the trivially copyable EOS object.

This replaces today's `EOSCRTP::PressureSoSImpl`, where each EOS launches its own kernel.

## Considered options

The prototype is on branch `prototype/crtp-dispatch-granularity` (`src/eos/PROTOTYPE_dispatch/`). It uses the `sod.yaml` Parts and 4.2M Particles, on an RTX 3080 (CUDA) and on OpenMP.

- **A: each EOS launches its own kernel (current code).** Rejected:
  - the physics is duplicated inside each launch;
  - it only works on contiguous ranges, so a non-contiguous layout would need an index-list launch in *every* EOS;
  - it cannot be called from another kernel.
- **B1: `eval()` plus one kernel per Part.** It measured the same speed as B2 on sorted or spatially coherent layouts. It was rejected as the default because it needs Particles grouped by Part, or per-Part index lists rebuilt every time Particles move. That clashes with spatial (ArborX) ordering and with ghosts appended at the end of the arrays.
- **B2v: parameters in a device View indexed by EOS id.** It performed the same as capture by value, but needs a device allocation. Rejected.

## Consequences

- **Divergence on random layouts.** On a fully random Part interleaving, B2 runs about 1.8× slower than B1, because GPU warps execute several EOS branches. Spatially coherent Parts, the realistic case, show no cost.
- **Closed set of EOS types.** The `switch` must list every EOS type at compile time, so the set of EOS types is closed in each build. *From input to types* decides where that list comes from.
- **Later concurrency stays possible.** Per-Part launches on streams or a `Kokkos::Graph` can be added later without changing any EOS, because every EOS exposes only `eval()`. That is performance tuning and is not decided here.
- **No EOS/material-model fusion.** The pipeline places the EOS before ghost refresh and the material model after pass A, so the two cannot be fused into one kernel.
