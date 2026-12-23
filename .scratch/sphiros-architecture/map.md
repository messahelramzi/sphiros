# Map: SPHiros architecture

Label: wayfinder:map

## Destination

An architecture spec for SPHiros (`.scratch/sphiros-architecture/spec.md`, plus ADRs for the hard-to-reverse calls). It defines the module boundaries, the Particle data model and the static-polymorphism (CRTP) scheme at every extension point: EOS, material model, kernel, spatial solver, time integrator, I/O. It should be sharp enough for `/to-spec` → `/to-tickets` to slice into a build, with the Sod shock tube (`examples/sod.yaml`) as the first target.

## Notes

- **Domain**: an SPH hydrocode in C++20, using Kokkos for on-node parallelism, MPI for distributed memory, ArborX for neighbour search, PDI for I/O, and yaml-cpp/CLI11 for input. Vocabulary is in `GLOSSARY.md` (Simulation, Part, Particle, EOS).
- **Skills**: every grilling ticket calls `grilling` + `domain-modeling`. Use `codebase-design` vocabulary (module, interface, seam, depth) when discussing module boundaries.
- **Standing constraints**:
  - Static polymorphism (CRTP style) for GPU portability; no virtual dispatch in device code.
  - Backends: OpenMP, CUDA and HIP must work; SYCL is nice to have.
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
- [ArborX neighbour search](issues/04-arborx-neighbour-search.md): v2.1, header-only, all four backends. Rebuild the BVH each step (no refit) and build a CRS neighbour list once per step for reuse. Per-Particle h needs custom AccessTraits. `DistributedTree` creates no ghosts, so SPHiros owns the halo. Pacman shows compute-on-owner distributed callbacks.

## Not yet specified

- **Input YAML schema**: the final shape of `sod.yaml`-style input. Hangs on *From input to types*.
- **Material-model interface for solids**: stress, deviatoric rates, history variables, and how they fit alongside the EOS. Hangs on *CRTP dispatch granularity* and *Particle data model*.
- **Time integrator and spatial-solver interfaces**: hang on *Time-step pipeline and module boundaries*. This includes time-step control (fixed dt as in the Fortran, or a CFL condition) and the order of predictor and output.
- **Interaction across Parts**: neighbour pairs that span two Parts (e.g. the Sod contact), and how each side evaluates its own EOS. Hangs on *Particle data model*.
- **Boundary conditions**: walls, symmetry, inflow/outflow. The Fortran uses mirror-plane ghosts, so how do those coexist with MPI halo ghosts?
- **CRTP coding rules** (future `/code-review` standards):
  - base forwarders marked `KOKKOS_FUNCTION`
  - public `Impl` methods
  - no `auto` return on methods that launch kernels
  - `static_assert(std::is_trivially_copyable_v<…>)`
  - `Kokkos_ENABLE_CUDA_CONSTEXPR` kept OFF

  Hangs on *CRTP dispatch granularity*.
- **SYCL commitment**: if SYCL stays a goal, virtuals, function pointers, recursion and any variant are permanently excluded from kernels. Revisit if SYCL becomes required or is dropped.
- **Toolchain and dependency pins**: ArborX v2.1 CI tests Kokkos 4.5/4.6, while Kokkos 5 (used by pacman, and C++20-only) is untested by ArborX. Pick the Kokkos/ArborX/PDI versions and minimum NVCC/ROCm before the build spec.
- **Unit convention**: one fixed system or unit-agnostic. The Fortran examples mix SI with g/cm³–Mbar–µs.

## Out of scope

- Load-balancing and domain-decomposition algorithms
- GPU performance tuning
- Writing production code (this map produces decisions, not deliverables)
