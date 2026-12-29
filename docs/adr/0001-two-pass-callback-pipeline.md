# Two pair passes per time step, run as ArborX pure callbacks with no stored neighbour list

Status: accepted

A rate evaluation in SPHIROS runs two pair passes, each one an ArborX pure-callback query over the local BVH of owned and ghost Particles. **Pass A** accumulates the grad-h Ω_i and dρ_i/dt. **Pass B** accumulates momentum, energy and dissipation. The two passes are separate because pass B reads Ω_j and the stress of the *neighbour* (as in the reference Fortran code, Messahel & Zisis 2020), so every Ω must be finished and refreshed on ghosts before any pass-B pair runs. The same is true for solids, which need ∇v_i before stress.

No neighbour list is stored. The BVH is built once per step and queried twice, once per pass. This saves the CRS memory, about 240 MB per 10⁶ Particles at 60 neighbours, and it saves building the list. The cost is a second tree traversal, and the pair loop's divergence follows the tree walk.

The pipeline itself only commits to a per-pair functor that is called for (i, j) and writes only to i. Gathering into i this way needs no atomics.

## Considered options

- **CRS list built once per step and reused by both passes.** This is what the *ArborX neighbour search* research recommended. It uses O(N·n_nbr) memory, plus a build, and enables plain `parallel_for` pair loops. It was rejected to save time and memory. It is still the fallback (see Consequences).
- **One fused pair pass.** This is impossible, because of the Ω_j dependency described above.
- **Material model, external forces and assembly inside the pair callback.** This was rejected: those stages are per-Particle. Running them per pair would repeat the work for every neighbour, and it would be wrong for solids.

## Consequences

- **Callback contract risk.** The ArborX docs say a callback "may be invoked more than once for the same (predicate, value) pair". In ArborX v2.1, the spatial BVH traversal (`src/spatial/detail/ArborX_TreeTraversal.hpp`, the `FullTree` path) is one thread per predicate and calls the callback exactly once per matching leaf. Repeated calls come only from the CRS two-pass path. The design therefore relies on implementation behaviour, not on the documented contract. Three guards apply:
  - never return `early_exit` from a pair functor;
  - pin the ArborX version;
  - keep a unit test that counts callback invocations per pair.

  If a future ArborX breaks this, switch the passes to a CRS list. The functors stay the same.
- **Two halo points per step.** The first ghost refresh, before the tree is built, carries ρ, u, h, p and c. The second, between passes A and B, carries Ω (and later ∇v).
- **Verlet skin is off the table.** A Verlet skin needs a stored list, and ArborX has no refit, so the tree is rebuilt every step.
