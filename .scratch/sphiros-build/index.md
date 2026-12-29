# SPHIROS build: Sod first

Build tickets sliced from §15 of the [architecture spec](../sphiros-architecture/spec.md). Tracker: local markdown; a ticket is takeable when every ticket it is blocked by is `Status: done`. Claim one by adding `Assignee:` under `Blocked by:`.

| # | ticket | blocked by |
|---|---|---|
| 01 | [CMake skeleton, toolchain checks and CI](issues/01-build-skeleton.md) | — |
| 02 | [`Particles<D>` store and field descriptors](issues/02-particles.md) | 01 |
| 03 | [EOS types, dispatch, and the Inviscid material model](issues/03-eos-and-inviscid.md) | 01 |
| 04 | [Kernel types and the kernel test](issues/04-kernels.md) | 01 |
| 05 | [Strict YAML input, lattice generator and start-up dispatch](issues/05-input.md) | 02, 03, 04 |
| 06 | [BVH with `SymmetricSphere` and pure callbacks](issues/06-neighbour-search.md) | 02 |
| 07 | [Mirror-plane ghosts on one rank](issues/07-mirror-ghosts.md) | 02 |
| 08 | [Rate evaluation for Inviscid, `number_density`](issues/08-spatial-solver.md) | 03, 04, 06, 07 |
| 09 | [Liu leapfrog and the Driver loop](issues/09-leapfrog-and-driver.md) | 05, 08 |
| 10 | [VTKHDF output via PDI — 1D Sod runs end to end](issues/10-vtkhdf-output.md) | 02, 09 |
| 11 | [1D validation tooling and gates](issues/11-validation-1d.md) | 10 |
| 12 | [Fixed ownership, `DistributedTree` send-lists and the MPI halo](issues/12-mpi-halo.md) | 06, 07, 09 |
| 13 | [HDF5 checkpoint and exact restart](issues/13-checkpoint-restart.md) | 10, 12 |
| 14 | [2D planar Sod and Sedov](issues/14-validation-2d.md) | 11 |
| 15 | [Restart check in 2D and 3D](issues/15-restart-2d-3d.md) | 13, 14 |
| 16 | [User and developer documentation (Sphinx + Doxygen)](issues/16-documentation.md) | 14, 15 |
| 17 | [The `mass` and `volume` discretisations](issues/17-mass-and-volume-discretisations.md) | 14, 16 |
| 18 | [The remaining EOS types: Tait, JWL and Mie–Grüneisen](issues/18-eos-types.md) | 17 |

**First takeable:** 01. Then 02, 03 and 04 in parallel.

**Next takeable:** none yet (01–18 done; the density initialiser came with ticket 11's tooling).

**Not yet ticketed:** material models beyond Inviscid (Newtonian, hypoelastic, J2, artificial stress); the phase-change EOS (Schmidt cavitation, water with temperature); an irreversible burn fraction (per-Particle history).
