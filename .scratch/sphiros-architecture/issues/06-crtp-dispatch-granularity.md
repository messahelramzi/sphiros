# CRTP dispatch granularity

Type: prototype
Status: resolved
Blocked by: 03
Assignee: Ramzi MESSAHEL

## Question

At what granularity should CRTP extension points dispatch? Option A: each extension point launches its own kernel over whole Views (as `EOSCRTP::PressureSoSImpl` does now). Option B: each extension point exposes a per-Particle `KOKKOS_INLINE_FUNCTION` that the solver calls inside one fused kernel. Prototype both on the EOS and multi-Part case and compare readability, flexibility and kernel count.

Questions this must settle (from *Polymorphism on device*):
- Can Particles always be grouped by Part/EOS, or must one kernel ever evaluate mixed EOS types per Particle (via a tag + `switch`)?
- Will EOS and material-model evaluation be fused into larger SPH kernels? If so, the per-point `eval()` split is needed now.
- Are EOS parameters captured by value in the kernel, or stored in a `View` indexed by EOS id?

Input from *Time-step pipeline and module boundaries*: the EOS and the material model are **per-Particle stages that run before** the pair callbacks. Pass B only *reads* p_j, c_j and σ_j. So the pair functors that run inside ArborX callbacks (passes A and B) are the fused kernels. The prototype should check whether the EOS stage stays one kernel per Part or becomes a per-point `eval()` inside one per-Particle kernel.

## Answer

Resolved by prototype and discussion on 2026-12-24. The ADR is `docs/adr/0002-per-point-extension-points-single-kernel.md`. The prototype is on branch `prototype/crtp-dispatch-granularity` (commit 4a1ab77, `src/eos/PROTOTYPE_dispatch/`, run with `run.sh [N]`). That branch is never merged.

**Decision.**
- **Granularity.** Every extension point (EOS, kernel, material model, external force) exposes per-point or per-pair `KOKKOS_FUNCTION` methods through its CRTP base. No extension point launches a kernel; only the Spatial solver does. The `PressureSoSImpl` launch in today's `EOSCRTP` goes away.
- **Mixed EOS types, not grouped.** The EOS stage is one kernel over all Particles. It dispatches on each Particle's EOS id with a tag + `switch` over a compile-time list of EOS types. Particles need not be grouped by Part.
- **Parameters by value.** The EOS table is captured by value, with one fixed-capacity `Kokkos::Array` per EOS type, so types may have different parameter counts. Large data, such as a tabulated EOS, goes in View members of the EOS object, which stays trivially copyable.
- **No EOS/material-model fusion.** The pipeline places the EOS before ghost refresh and the material model after pass A.
- **Later option.** Concurrency across Parts with streams or a `Kokkos::Graph` can be added later as a per-Part launcher, with no EOS change. That is performance tuning and outside this map.

**Measurements.** CUDA, RTX 3080, 4.2M Particles, three Parts from `sod.yaml`, time per EOS stage:

| layout | A: per-EOS launch | B1: per-Part kernels | B2: one kernel |
|---|---|---|---|
| sorted by Part | 0.87 ms | 0.87 ms | 0.91 ms |
| blocks of 256 | n/a | 0.88 ms | 0.91 ms |
| random | n/a | 1.02 ms | 1.80 ms |

- B2's sorted and block figures include an extra σ write.
- On OpenMP the variants are within noise, except B1 on the random layout (28 ms).
- Every variant matches a host reference exactly on both backends.
- The captured table is 384 B for 8 instances per type.

**Bugs the prototype hit.** `create_mirror_view` aliases the source View on host backends, which corrupted the shuffled layout in place. This is worth a coding rule.
