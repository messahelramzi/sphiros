Profiling
=========

SPHIROS reports its phases to `Kokkos Tools <https://github.com/kokkos/kokkos-tools>`_: every kernel
has a label (``sphiros::<Class>::<what>``), and every phase of the program opens a *region* named after
it, so a tool attributes kernels, MPI waits, copies and I/O to the phase that ran them. Without a tool
loaded, a region costs one branch.

Running with a tool
-------------------

The tools are plugins, loaded at run time. ``config/spack-tools.yaml`` installs them in their own
Spack environment (they need not share ``sphiros-dev``'s):

.. code-block:: bash

   spack env create sphiros-tools config/spack-tools.yaml
   spack -e sphiros-tools install
   T=$(spack -e sphiros-tools location --env)/.spack-env/view/lib

   # where the time goes, as a tree of regions and kernels, summed over the ranks
   mpiexec -n 4 sphiros examples/sedov_2d.yaml --kokkos-tools-libs=$T/libkp_space_time_stack.so
   # each kernel's time, flat (read the .dat files with kp_reader)
   sphiros examples/sod.yaml --kokkos-tools-libs=$T/libkp_kernel_timer.so

The space-time stack prints the regions as a tree, each with its share of the run and of its parent.

The regions
-----------

.. code-block:: text

   sphiros::startUp
     sphiros::startUp::read_source            (a file source)
     sphiros::startUp::initial_particles      (or sphiros::readCheckpoint at a restart)
     sphiros::partition, sphiros::sortByPartAndCell, sphiros::Particles::permute
     sphiros::initialiseDensity               (summation)
     sphiros::runTimeLoop
       sphiros::Leapfrog::start
       sphiros::runTimeLoop::observe          (sphiros::OutputWriter::write, sphiros::CheckpointWriter::write)
       sphiros::runTimeLoop::step
         sphiros::Leapfrog::advance
         sphiros::Leapfrog::evaluate
           sphiros::SpatialSolver::computeRates
             sphiros::GhostRefresh::haloPointOne   (MPIHalo, PeriodicGhosts, MirrorGhosts build)
             sphiros::BVHSearch::build             (ArborX::BVH::BVH inside)
             sphiros::SpatialSolver::computeRates::pass_a
             sphiros::GhostRefresh::haloPointTwo   (MPIHalo, PeriodicGhosts, MirrorGhosts update)
             sphiros::SpatialSolver::computeRates::stress   (non-Inviscid Parts)
             sphiros::SpatialSolver::computeRates::pass_b
             sphiros::SpatialSolver::computeRates::dt_bounds

``tests/spatial_solvers/rates.cpp`` (``AToolSeesEachStageAsANestedRegion``) checks the rate
evaluation's part of this tree through the tools' own callbacks.

Adding a region
---------------

Open a ``sphiros::ProfilingRegion`` (``src/common/profiling.hpp``) at the top of a phase function, or
in a block around a phase inside one:

.. code-block:: cpp

   void haloPointTwo(Particles<D>& particles) {
       const ProfilingRegion region("sphiros::GhostRefresh::haloPointTwo");
       ...
   }

* **A function's region** is named ``sphiros::<Class>::<function>`` (``sphiros::<function>`` for a free
  function), like the kernels' labels.
* **A phase inside a function** extends its function's name, ``sphiros::SpatialSolver::computeRates::pass_a``,
  as ArborX names its own (``ArborX::BVH::BVH::compute_linear_ordering``): a flat listing then groups a
  function's phases.
* **RAII, never a bare pushRegion/popRegion pair.** ``ProfilingRegion`` is Kokkos's ``ScopedRegion``: it
  pushes at construction and pops at scope exit, on every path. A step can throw (``DtBelowMinimum``, an
  input or file error) and leave a manual pair unbalanced, which garbles every region after it. ArborX
  pairs pushes and pops by hand inside its functions, where it does not throw; SPHIROS does not.
* **Host code only**: a region is a host call, never inside a kernel.
* **Phases, not loops**: a region per call of a phase, not per Particle or per pair; inside the time
  loop, one per stage of a step.

What a profile showed
---------------------

The first profile, the 2D Sedov example on 4 ranks of 2 threads (2026-12-29), spent 53 % of the run
in ``sphiros::MPIHalo::buildSendLists``: the distributed query was issued for every Owned Particle and
also searched its own rank, finding every local pair at each step only to drop it. Querying only the
Particles whose sphere meets another rank's box (``boundaryQueries``,
``src/neighbour_search/distributed_search.hpp``) finds the same remote neighbours, and the output stays
bit for bit the same: the send lists fell from 11.4 s to 2.9 s, the run from 21.4 s to 12.4 s. The pair
passes A and B, the physics, now take 58 % of it.
