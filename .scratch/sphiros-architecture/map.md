# Map: SPHiros architecture

Label: wayfinder:map

## Destination

An architecture spec for SPHiros (`.scratch/sphiros-architecture/spec.md`, plus ADRs for the hard-to-reverse calls). It defines the module boundaries, the Particle data model and the static-polymorphism (CRTP) scheme at every extension point: EOS, material model, kernel, spatial solver, time integrator, I/O. It should be sharp enough for `/to-spec` → `/to-tickets` to slice into a build, with the Sod shock tube (`examples/sod.yaml`) as the first target.

## Notes

- **Domain**: an SPH hydrocode in C++20, using Kokkos for on-node parallelism, MPI for distributed memory, ArborX for neighbour search, PDI for I/O, and yaml-cpp/CLI11 for input. Vocabulary is in `GLOSSARY.md` (Simulation, Part, Particle, EOS).
- **Skills**: every grilling ticket calls `grilling` + `domain-modeling`. Use `codebase-design` vocabulary (module, interface, seam, depth) when discussing module boundaries.
- **Standing constraints**:
  - Static polymorphism (CRTP style) for GPU portability; no virtual dispatch in device code.
  - Backends: OpenMP, CUDA and HIP must work. SYCL is kept SYCL-safe only, checked by a nightly compile-only job ([SYCL commitment](issues/20-sycl-commitment.md)).
  - The architecture must accommodate fluids (Euler, Navier–Stokes) **and** solids (elastic, elasto-plastic), even though Euler is built first.
  - MPI is designed at interface level only (ownership, halo/ghost seam, distributed neighbour search).
  - A Simulation has several Parts, which may use different EOS types; several Parts may share one EOS instance.
  - `comp_sph_fortran/` is a reference for algorithms and validation only. The new design does not mirror its structure.
  - The README project structure is a first draft, not a constraint.
- **Reference codes**: https://gitlab.com/tom_dubrunfaut-group/pacman, for its use of ArborX and distributed ArborX with callbacks.
- **Repo facts**:
  - ADRs go in `docs/adr/` (tracked). Only Doxygen's output (`docs/html/`, `docs/latex/`) is gitignored.
  - `comp_sph_fortran/` is gitignored (uncommitted change), so it exists only in the main checkout at `/home/rawg/workspace/sphiros/comp_sph_fortran`.
- **Known issues** (to fix in the build, not here):
  - `src/eos/eos_stiffened_gas.hpp` stores `sos = γ(p+p∞)/ρ`, which is the speed of sound squared (missing `sqrt`).
  - `EOSCRTP::PressureSoS()` passes empty Views, so it does nothing.
  - `src/sphiros.cpp` builds `host_sos` as a mirror of `p` instead of `sos`.

## Decisions so far

<!-- one line per resolved ticket: [title](issues/NN-slug.md): gist -->

- [Fortran algorithm inventory](issues/02-fortran-algorithm-inventory.md): explicit compressible grad-h SPH (continuity density, Gaussian kernel, h from ρ, Price/Zisis dissipation, fixed-dt leapfrog, mirror ghosts, hard-wired EOS); 12 defects found; validation data is in the tarball.
- [PDI for I/O](issues/05-pdi-io.md): declarative, host-only (device Views need host mirrors; Kokkos support is an unmerged draft); parallel HDF5 needs app-computed offsets; pycall can drive meshio output but clashes with the existing interpreter; no XDMF/VTK, so the app writes a sidecar; available in Spack.
- [Polymorphism on device](issues/03-polymorphism-on-device.md): CRTP is the only approach portable across OpenMP/CUDA/HIP/SYCL. The current kernel-per-EOS pattern is portable but limited; recommended shape is a per-point `eval()` plus a host launcher. No `std::variant` or virtuals in device code; use tag + `switch` for per-Particle mixing.
- [Time-step pipeline and module boundaries](issues/01-time-step-pipeline.md): the Driver owns the loop and a `Leapfrog` TimeIntegrator advances one step through the Spatial solver's rate evaluation. The stages are h → EOS → ghost refresh → BVH → pass A (Ω, dρ/dt) → ghost refresh → material model → pass B (forces, energy, dissipation, CFL) → external forces and assembly. Pair passes are ArborX pure callbacks with no stored list ([ADR 0001](../../docs/adr/0001-two-pass-callback-pipeline.md)). dt is fixed or CFL, chosen in the input. Observers handle output.
- [CRTP dispatch granularity](issues/06-crtp-dispatch-granularity.md): extension points expose only per-point or per-pair `KOKKOS_FUNCTION`s, and only the Spatial solver launches kernels. The EOS stage is one kernel over all Particles with tag + `switch` on the EOS id, and the EOS table is captured by value in per-type arrays ([ADR 0002](../../docs/adr/0002-per-point-extension-points-single-kernel.md)). It was prototyped on CUDA and OpenMP, and Particles need not be grouped by Part.
- [Particle data model](issues/07-particle-data-model.md): one global struct-of-arrays store, `Particles` (rank-2 `View<Real*[D]>`, device-only), with `part_id` as a tag and Ghost Particles appended after Owned Particles. `Particles` grows all its fields together. Five field classes and a host-side field-descriptor list drive halo exchange and I/O. The solid field group is allocated for every Particle when any Part is solid. An `int64` global id makes reordering at step boundaries safe, and precision is `Real = double` ([ADR 0003](../../docs/adr/0003-single-particle-store.md)).
- [From input to types](issues/08-from-input-to-types.md): there are two kinds of choice. EOS and material models are mixed per Particle, through a type-list tag + `switch` reached via the Part. Kernel, formulation and integrator are one per Simulation, through a host `switch` over pre-instantiated solver templates. There is one handwritten type list per family, generated device dispatch, named scalar parameters parsed generically, fixed per-type capacity, and strict YAML with named entries ([ADR 0004](../../docs/adr/0004-closed-type-lists-from-input.md)). The EOS is renamed IdealGas.
- [Spatial dimension](issues/09-spatial-dimension.md): D is a compile-time template parameter (`Particles<D>`, `Point<D>`, solver, integrator), with all of 1, 2 and 3 instantiated and picked at start-up, trimmable with `SPHIROS_DIMENSIONS`. The input states `dimension` explicitly. Symmetric tensors are packed as NSym(D). A 1D ArborX BVH was verified on OpenMP ([ADR 0005](../../docs/adr/0005-compile-time-dimension.md)).
- [Reference parity and validation policy](issues/10-reference-parity-policy.md): acceptance is against exact solutions, not Fortran parity. Every defect is fixed (the Gaussian is renormalised). The compressible formulation is ported with `pa_sph` 1, 2 and 4 and with Gaussian and cubic-spline kernels. Output is VTKHDF only. The first suite is Fortran 1D cases 01–03, `sod.yaml`, planar Sod in 2D and Sedov in 2D, with L1 and convergence gates in Python `tests/validation/` ([ADR 0006](../../docs/adr/0006-validate-against-exact-solutions.md)).
- [Kernel and smoothing-length interface](issues/11-kernel-and-smoothing-length.md): kernels provide W, gradWFactor and dWdh, plus constexpr κ and σ_D (Gaussian renormalised, cubic spline). h = η(m/ρ)^{1/D} is algebraic. One discretisation option (mass, volume or number_density) picks the matched density, momentum and Ω. Ω is always on, and density is continuity only. There is an optional start-up summation-density initialiser (Newton on h, Shepard filter, all Parts, keeps the input p through EOS `energyFromPressure`).
- [Output and restart through PDI](issues/12-output-and-restart.md): one VTKHDF file per step (UnstructuredGrid with vertex cells, one piece per rank), with data written by PDI `decl_hdf5` into a skeleton that `io` writes with HDF5, because PDI cannot write string attributes. Host-mirror staging is temporary until PDI supports Kokkos. Checkpoints are separate flat HDF5 files read by block, then migrated. There is no pycall, and PDI is required ([ADR 0007](../../docs/adr/0007-vtkhdf-output-via-pdi.md)).
- [Neighbour search interface](issues/13-neighbour-search-interface.md): `neighbour_search` hides ArborX behind `forEachPair(i, j, x_ij, r²)`, with a brute-force backend for tests. Every pass uses one exact symmetric criterion, d < max(κh_i, κh_j) with self included, through a custom `SymmetricSphere` predicate over `Sphere{x_j, κh_j}` leaves. This was verified against brute force in 1D, 2D and 3D with one callback per pair. Kernels cut off at r ≥ κh, and the initialiser rebuilds the BVH each iteration ([ADR 0008](../../docs/adr/0008-exact-symmetric-neighbours-via-custom-arborx-predicate.md)).
- [MPI ownership and halo exchange](issues/14-mpi-ownership-and-halo.md): fixed ownership with no migration (a one-time space-filling-curve partition at start-up and restart). Each step, a `DistributedTree` with the `SymmetricSphere` predicate builds the ghost send-lists. Halo point 1 rebuilds ghosts, and halo point 2 updates Ω in place. Packing is on the device, with point-to-point MPI and GPU-aware MPI as an option. Mirror ghosts come after the MPI halo, built from owned + MPI ghosts ([ADR 0009](../../docs/adr/0009-fixed-ownership-distributedtree-ghosts.md)).
- [CRTP coding rules](issues/15-crtp-coding-rules.md): seven blocking rules (DEV-01 to DEV-07) and one guidance item, to live in `docs/standards/device-code.md`. They are enforced by C++20 concepts per family, a templated kernel test, CMake target dependencies and a configure check. Hosted CI runs OpenMP plus a CUDA compile-only job; GPU tests run on a self-hosted runner.
- [Rate-evaluation interface](issues/16-rate-evaluation-interface.md): Liu's leapfrog as in the Fortran, generalised to variable dt. `computeRates(Particles<D>&)` works in place and returns the local CFL minimum, which the Driver reduces. Observers run between evaluation and update, so output is consistent at tⁿ. The half-step values, previous rates and dt_{n−1} persist, so restart is exact. XSPH is out of scope.
- [Input file schema](issues/17-input-file-schema.md): the full YAML layout (simulation, eos, material_models, parts, particles, solver, time_integration, boundaries, output, checkpoint). Initial Particles come from lattice generators or a meshio file, with `state: {rho, p | u, v}`. Either `dt` or `cfl` is given. Restart is the CLI flag `--restart`. Mirror planes have a type per plane. SPHiros is unit-agnostic, with an optional label.
- [Material-model interface for solids](issues/18-material-model-interface.md): the interface fits Inviscid, Newtonian, hypoelastic and J2. ∇v is computed in pass A. Models provide per-point `deviatoricStress`, `deviatoricRate` (Jaumann), `project` and `effectiveSoundSpeed`. σ replaces −PI in every discretisation. A generic `project(predict|update)` hook in `Leapfrog` carries plasticity, and history changes only on update. There are two optional field groups (ADR 0003 amended). Artificial stress is designed in but off.
- [Interaction across Parts](issues/19-interaction-across-parts.md): every pair term applies unchanged across Parts, as in the Fortran, with each side's own EOS values. One switch, `conductivity_across_parts` (default `true`), can turn off the energy conductivity between Parts. v_sig uses each side's `effectiveSoundSpeed`. Fluid–solid interfaces are handled only by the SPH sums.
- [SYCL commitment](issues/20-sycl-commitment.md): the code stays SYCL-safe but SYCL is not supported. A new rule, DEV-08, bans exceptions, RTTI, `std::cout` and `long double` in device code and requires trivially copyable captures. A nightly, non-blocking compile-only job checks it. The research covers only SYCL compile support.
- [Toolchain and dependency compatibility](issues/21-toolchain-pins-research.md): ArborX 2.1 has no upper Kokkos bound and was verified here against Kokkos 5.1.1, 5.2.2 (CUDA, GPU) and 5.3.1. Kokkos 5.x minimums are C++20, CMake 3.25.2 (CUDA), GCC 10.4, NVCC 12.2, ROCm 6.2 and oneAPI 2024.2.1. Relaxed constexpr can stay OFF. PDI 1.13 needs HDF5 1.10.7–2.x and has no Kokkos support yet. Spack concretises set A (Kokkos 5.2.2, ArborX 2.1, PDI 1.13.0, HDF5 1.14).
- [ArborX neighbour search](issues/04-arborx-neighbour-search.md): v2.1, header-only, all four backends. Rebuild the BVH each step (no refit) and build a CRS neighbour list once per step for reuse (for the pair passes, ADR 0001 rejected this in favour of pure callbacks). Its sphere-leaf symmetric recipe tests the sum, not the max; it is superseded by ADR 0008. Per-Particle h needs custom AccessTraits. `DistributedTree` creates no ghosts, so SPHiros owns the halo. Pacman shows compute-on-owner distributed callbacks.

## Not yet specified

_Nothing left in the fog: every remaining question is a ticket. When they are closed, write `.scratch/sphiros-architecture/spec.md` (the destination) from the tickets and ADRs._


## Out of scope

- Load-balancing and domain-decomposition algorithms, including migration of Particles between ranks, which comes with load balancing (ruled in [MPI ownership and halo exchange](issues/14-mpi-ownership-and-halo.md))
- Multi-stage time integrators (RK, predictor–corrector): only `Leapfrog` is designed for, ruled in [Time-step pipeline and module boundaries](issues/01-time-step-pipeline.md)
- 2D axisymmetric (r–z) formulation: a new formulation type, not a dimension change, and not needed for Sod or the Fortran validation set. Ruled in [Spatial dimension](issues/09-spatial-dimension.md)
- Weakly compressible formulation (`sph_sol=1` path) and `pa_sph=3` (broken, intent unknown): only the fully compressible formulation with `pa_sph` 1, 2 and 4 is ported. Ruled in [Reference parity and validation policy](issues/10-reference-parity-policy.md)
- Phase-change validation (Fortran 1D case 07): ruled in [Reference parity and validation policy](issues/10-reference-parity-policy.md)
- XSPH velocity averaging: off in every Fortran example and defective (#6). Ruled in [Rate-evaluation interface](issues/16-rate-evaluation-interface.md)
- Boundary conditions beyond mirror planes (walls, inflow, outflow): Sod, Sedov and the Fortran validation cases need only slip and stick mirror planes. Ruled in [Input file schema](issues/17-input-file-schema.md)
- Contact and penetration algorithms between separate bodies: fluid–solid interfaces are handled only by the SPH sums. Ruled in [Interaction across Parts](issues/19-interaction-across-parts.md)
- SYCL runtime and Intel GPU validation, GPU-aware MPI with SYCL: SYCL is compile-checked only. Ruled in [SYCL commitment](issues/20-sycl-commitment.md)
- GPU performance tuning
- Writing production code (this map produces decisions, not deliverables)
