Testing
=======

Every change is tested first (red, then green), at the public interface of a module. The suites:

=============================  ===================================================================
``tests/particles``            the store: capacity, global ids, permutations, the (Part, cell) sort
``tests/eos``                  each EOS's values and round trip; mixed-type dispatch; the concept
``tests/kernels``              typed over every kernel and D: zero at and beyond κh, ∫W = 1,
                               ∂W/∂h against finite differences; values against reference formulas
``tests/input``                every key parsed, every error refused with its message
``tests/neighbour_search``     neighbour sets against brute force with a jump in h, D = 1, 2, 3;
                               one callback per pair; the distributed search on several ranks
``tests/ghosts``               mirror images and corners; the MPI halo on 2 and 4 ranks
``tests/spatial_solvers``      rates of two-Particle and lattice configurations against hand
                               values; conservation of mass, momentum and energy
``tests/time_integrators``     the leapfrog against analytic motions; variable dt
``tests/io``                   VTKHDF writing and reading; end-to-end runs of the binary, output
                               and restart (1D, 2D, 3D, several rank counts)
``tests/driver``               the start-up dispatch, the CLI, the partition, the time loop, the
                               checkpoint round trip in every D
``tests/standards``            the build rules themselves (the DEV-07 scan, the constexpr check)
``tests/validation``           exact solvers and the validation gates (:doc:`../validation/index`)
``tests/docs``                 the input reference's completeness
=============================  ===================================================================

Running them
------------

.. code-block:: bash

   ctest --test-dir build -LE validation -j 8      # everything but the validation ladders
   ctest --test-dir build -L validation            # the validation gates
   ctest --test-dir build -R restart_end_to_end    # one group

MPI tests run through ``mpiexec`` with their rank count in the name (``mpi_halo_4``,
``restart_end_to_end_2_to_4_ranks``), up to 4 ranks. On a machine with fewer cores, Open MPI refuses
them unless told to oversubscribe: configure with ``-DMPIEXEC_PREFLAGS=--oversubscribe``, as CI does.
The Python tests need ``SPHIROS_TEST_PYTHON`` (:doc:`../user/install`).

Writing tests
-------------

* Test behaviour through the public interface, not internals; name tests as statements
  (``TheFullViscosityConservesEnergyIn1DOnly``).
* Expected values come from an independent source: a hand calculation, a published value, an exact
  solution, never the code's own formula.
* When a test passes on its first run, break the code on purpose and check that it fails (a
  mutation check).
* C++ tests that run on the device are typed over D where the behaviour depends on it, and run on
  every Kokkos backend; GPU suites run in the GPU CI job or by hand (``ci/run-gpu-tests.sh``).

Validation baselines
--------------------

The regression gate compares against ``tests/validation/baseline_*.json``. A deliberate change of the
numerics rewrites them (``SPHIROS_UPDATE_BASELINE=1``) in the same commit, with the reason; the
documentation's tables follow automatically, and the profile figures are regenerated with
``docs/validation/make_figures.py`` (:doc:`../validation/index`).

Coverage
--------

Configure a Debug build with ``-DSPHIROS_COVERAGE=ON`` (GCC; lcov and genhtml on the ``PATH``, as in
``config/spack-ghci.yaml``) and build the target ``coverage``: it runs the tests, but the
validation gates and the tests labelled ``slow``, and writes the line and function coverage of
``src/`` to ``<build>/coverage/html/index.html``. The ``slow`` ones are the long simulation runs
(the 2D Sedov example, the 3D restarts, Sod and the explosive against water on 2 and 4 ranks):
instrumented, they run about 15 times slower than optimised and outlast their timeouts, while the
shorter runs execute the same driver, output and restart code. The coverage build compiles at
``-O1`` with plain counter updates (``cmake/SPHirosCoverage.cmake``), and gives the simulation runs
``SPHIROS_TEST_THREADS`` OpenMP threads per rank, a quarter of the cores by default: each reserves
its ranks × threads cores, so ctest runs fewer of them at once.

.. code-block:: bash

   cmake -B build-coverage -S . -DCMAKE_BUILD_TYPE=Debug -DSPHIROS_COVERAGE=ON
   cmake --build build-coverage -j 4
   cmake --build build-coverage --target coverage

The target ``doc`` publishes the report in the documentation, under ``coverage/``, when the build has
one: its own (``SPHIROS_COVERAGE_REPORT``, by default ``<build>/coverage/html``) or another build's,
``-DSPHIROS_COVERAGE_REPORT=<debug build>/coverage/html``, as CI does.

Beside the report, the target writes ``badge.json``: the line percentage of ``src/`` (lines hit over
lines found, as the report's header gives it) as a `shields.io endpoint
<https://shields.io/badges/endpoint-badge>`_, with its colour (``cmake/SPHirosCoverageBadge.cmake``).
CI adds that percentage to the summary of each run, and the README's coverage badge reads the copy it
publishes at ``https://messahelramzi.github.io/sphiros/coverage/badge.json``.

.. only:: html

   The report of this documentation's build: `coverage/index.html <../coverage/index.html>`_ (absent
   when the documentation was built without one).

Labels and the CUDA check
-------------------------

The long simulation runs carry the label ``slow``; they run everywhere but in the target ``coverage``.
The validation ladders carry the ctest label ``validation`` (long); everything else runs in a few
minutes. With ``-DSPHIROS_VALIDATION=regression`` (CI) the gates run only the coarsest rung of each
ladder, against the stored values, and the order gates are skipped (:doc:`../validation/index`). On a machine with an NVIDIA GPU, build a CUDA configuration (Kokkos with ``+cuda``,
``nvcc_wrapper`` as the compiler) and run the same ``ctest``. ``ci/run-gpu-tests.sh`` does it all:
it builds the pinned dependencies for CUDA (``ci/install-deps.sh``; set ``CUDA_ARCH`` to the Kokkos
name of your GPU), configures, builds and runs the full suite. The self-hosted GPU workflow calls the
same script.
