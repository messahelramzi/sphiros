Checkpoint and restart
======================

Writing checkpoints
-------------------

A :confval:`checkpoint` section writes ``<prefix>_SSSSSSSS.vtkhdf``, SSSSSSSS being the step, at
the steps or times of :confval:`checkpoint.every`, and keeps the :confval:`checkpoint.keep` latest:

.. code-block:: yaml

   checkpoint: {prefix: chk/sod, every: {steps: 500}, keep: 2}

A checkpoint is a VTKHDF file in the output layout (ParaView opens it) that holds everything a
restart needs, in double precision: every evolved field, the half-step values and the rates of the
leapfrog, and the time, step and previous time step. Checkpoints are written after the output of
the same step and never change the time step.

Restarting
----------

.. code-block:: bash

   mpiexec -n 4 build/src/sphiros case.yaml --restart chk/case_00001000.vtkhdf

The input file still describes the run: the restart takes its Parts, solver, end time, output and
checkpoint settings from it, and the Particles from the checkpoint. So a restart can **extend a
run** (raise ``end_time``) or change what it writes; changing the physics (EOS parameters, the
kernel, the dissipation) gives a different run, not a continuation.

* **Any rank count** reads any checkpoint: the Particles are partitioned again.
* **The result is the uninterrupted run's.** On the same rank count it is identical bit for bit, in
  every dimension. On another rank count it is bit for bit in 1D; in 2D and 3D the new partition
  sums the neighbour contributions in another order, and the fields agree to round-off (measured:
  a relative 6e-16 in 2D, 4e-15 in 3D), as two uninterrupted runs on different rank counts do.
* **Output goes on**: numbering continues, and the ``.series`` index keeps the entries up to the
  checkpoint's time (those of an abandoned later run are dropped).
* The restart does not run the density initialiser, and does not write the output of the
  checkpoint's time again.

A checkpoint is refused if it is an output file, if its dimension is not the input's, if a field is
missing, or if it holds a ``part_id`` the input has no Part for.

Debugging a collapsing run
--------------------------

When the time step falls below :confval:`time_integration.dt_min` (default 1e-30, so only a
collapsed step) or is not finite, every rank writes a checkpoint of the state at that time and the
run stops with an error naming the file. Without a ``checkpoint`` section its name is
``<simulation.name>_checkpoint_SSSSSSSS.vtkhdf``. Raise ``dt_min`` to stop earlier, then restart
from the file with output every step to watch the Particles that drive the step down.
