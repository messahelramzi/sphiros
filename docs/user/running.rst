Running
=======

Command line
------------

.. code-block:: text

   sphiros <input.yaml> [--restart <checkpoint.vtkhdf>]

``input.yaml``
   The run's description (:doc:`input`). Relative paths inside it (``particles.file.path``) are
   relative to its directory; output and checkpoint prefixes are relative to the working directory.

``--restart <checkpoint.vtkhdf>``
   Continue from a checkpoint instead of the initial Particles (:doc:`checkpoint`).

``-h``, ``--help``
   Print the usage.

Kokkos reads its own options from the command line and the environment, for example
``--kokkos-print-configuration``, ``--kokkos-num-threads=8`` or ``--kokkos-device-id=1``; see the
`Kokkos initialisation guide
<https://kokkos.org/kokkos-core-wiki/ProgrammingGuide/Initialization.html>`_.

Parallel runs
-------------

SPHiros is an MPI program; run it with ``mpiexec`` (or your scheduler's launcher). Any rank count
works, one included:

.. code-block:: bash

   mpiexec -n 4 build/src/sphiros case.yaml

At a cold start rank 0 creates (or reads) every Particle; at a restart every rank reads its own share
of the checkpoint. Either way the Particles are then split into equal blocks along a space-filling
curve, and never move between ranks afterwards (:doc:`../theory/parallel`).

**On CPUs** (the OpenMP backend), give each rank its own cores and set the threads per rank:

.. code-block:: bash

   export OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads
   mpiexec -n 4 --map-by socket:PE=8 build/src/sphiros case.yaml

Without ``OMP_PROC_BIND``, Kokkos prints a warning at start-up; the run is correct, maybe slower.

**On GPUs** (CUDA or HIP), use one rank per GPU. Kokkos binds rank r to GPU r mod (GPUs per node)
unless told otherwise (``--kokkos-device-id``, or ``CUDA_VISIBLE_DEVICES`` per rank).

What it prints
--------------

Rank 0 prints a summary, a line every 500 steps and the end:

.. code-block:: text

   sod: 1D, 450 Particles in 2 Parts on 2 ranks, kernel Gaussian, discretisation number_density, integrator leapfrog
     step        0  t = 0.000000e+00  last dt = 0.000e+00
     step      500  t = 8.621728e-02  last dt = 1.830e-04
   sod: reached t = 2.000000e-01 after 1123 steps

Errors
------

Every error ends the run with a message on standard error and a non-zero exit status:

* **Input errors** name the file, the entry and the key (:doc:`input`). They are found before any
  computation.
* **A choice that is not compiled in** (a dimension or kernel trimmed by ``SPHIROS_DIMENSIONS`` or
  ``SPHIROS_KERNELS``) names the option to rebuild with.
* **A collapsed time step**: when dt falls below :confval:`time_integration.dt_min` or is not finite,
  every rank writes a checkpoint of the current state and the run stops with an error naming it.
  Restart from it, with output every step, to see what went wrong (:doc:`checkpoint`).
* **A failure on one rank** during the run aborts the whole job (``MPI_Abort``), since the other ranks
  may be waiting in a collective.
