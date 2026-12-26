Reproducibility and restart
===========================

Beyond accuracy, the tests check that the same physics comes out whatever the parallel layout:

**Rank count.** ``examples/sod.yaml`` on 2 and 4 ranks matches the 1-rank run bit for bit (the
tests allow 1e-10), on OpenMP and CUDA, with host-staged and GPU-aware MPI (``sod_ranks_*``).

**Restart.** The binary is stopped mid-run and restarted from its checkpoint, on the same and on
other rank counts (1→1, 2→2, 2→1, 2→4), and every output is compared with an uninterrupted run
(``restart_end_to_end_*``). In 1D the restart is identical bit for bit on every rank count. In 2D
(planar Sod in a strip) and 3D (in a box), with mirror planes on every side, it is identical on the
same rank count; on another, the new partition reorders the neighbour sums, and every field agrees
within a relative 1e-12 of its largest value (measured: 6e-16 in 2D, 4e-15 in 3D), as two
uninterrupted runs on different rank counts do.

**Backends.** The unit tests, the Fortran-parity tests and the end-to-end runs pass on OpenMP and
CUDA.

**The Fortran reference.** Apart from the validation gates, ``sod_fortran`` runs the whole pipeline
on the Fortran's 400-Particle air–air tube and compares the final state with the Fortran's, within
tolerances about twice the measured differences: the two codes differ by design (the renormalised
Gaussian, and the Fortran writing the half-step state), so the check is closeness, not bit parity
(:doc:`../developer/testing`).
